"""Bounded dielectric tissue/aqueous interface trial, not a new shell or camera trick.

Original air-facing material stays on external sclera and limbal collar. Explicit
native inner chart and closed iris are the only dielectric interfaces adjusted.
Existing corneal FRONT/BACK, iris pigment, roughness, SSS inputs, pupil, skin
and transforms are unchanged. Preset nominal index assumption, not a personal measurement.
"""
from array import array
import bpy,hashlib,math,json
from mathutils import Vector
CHAMBER=1.336
TAG='D210_TissueInterface'
OLD={'sclera':1.4,'iris':1.39}
EXPECTED_INNER_COUNT=7296
def socket(node,name):
    s=[x for x in node.inputs if x.name==name]
    assert len(s)==1,name
    return s[0]
def princ(m,expected):
    if m is None or not m.use_nodes:raise ValueError('No inherited tissue graph')
    n=[n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED']
    if len(n)!=1:raise ValueError('One Principled BSDF expected')
    n=n[0]
    for name,value in [('IOR',expected),('Transmission Weight',0.),('Coat Weight',0.),('Emission Strength',0.),('Metallic',0.)]:
        q=socket(n,name)
        if q.is_linked or abs(q.default_value-value)>1e-5:raise ValueError('Unrecognized original tissue graph '+name)
    if not all(socket(n,k).is_linked for k in ('Base Color','Roughness')):raise ValueError('Expected inherited procedural tissue')
    return n
def graph(m,omit_ior=False):
    rows=[]
    for n in m.node_tree.nodes:
        inputs={}
        for k,q in enumerate(n.inputs):
            if not hasattr(q,'default_value'):continue
            if omit_ior and n.type=='BSDF_PRINCIPLED' and q.name=='IOR':continue
            v=q.default_value
            try:v=tuple(v)
            except TypeError:pass
            inputs[f'{k}:{q.name}']=(q.is_linked,v)
        rows.append((n.name,n.type,getattr(n,'distribution',None),getattr(n,'subsurface_method',None),inputs))
    links=[(l.from_node.name,l.from_socket.identifier,l.to_node.name,l.to_socket.identifier) for l in m.node_tree.links]
    return hashlib.sha256(json.dumps([rows,links],sort_keys=True).encode()).hexdigest()
def geom_stamp(m):
    h=hashlib.sha256()
    for v in m.vertices:h.update(array('f',v.co).tobytes())
    for e in m.edges:h.update(array('i',e.vertices).tobytes())
    for p in m.polygons:h.update(array('i',(len(p.vertices),*p.vertices,int(p.use_smooth))).tobytes())
    for uv in m.uv_layers:
        a=array('f',[0])*(len(uv.data)*2);uv.data.foreach_get('uv',a);h.update(uv.name.encode()+a.tobytes())
    for n in m.corner_normals:h.update(array('f',n.vector).tobytes())
    if m.shape_keys is not None:raise ValueError('Target optics not expected to have shape keys')
    return h.hexdigest()
def get(scene,prefix,role,side):
    o=scene.objects.get(f'{prefix} | {role} {side}')
    if o is None or o.type!='MESH':raise ValueError('Missing exact optical object '+role+' '+side)
    return o
def topology_closed(m):
    edges={};orient={}
    for p in m.polygons:
        v=tuple(p.vertices)
        for a,b in zip(v,v[1:]+v[:1]):
            k=(min(a,b),max(a,b));edges[k]=edges.get(k,0)+1;orient[k]=orient.get(k,0)+(1 if a<b else -1)
    if any(n!=2 for n in edges.values()) or any(orient.values()):raise ValueError('Open/invalid material domain shell')
def scleral_domains(o):
    m=o.data
    if (len(m.vertices),len(m.polygons))!=(8962,17920):raise ValueError('Expected native 70-ring scleral body')
    # Model contract verified in baseline: inner pole then rings 0..28,
    # transitional lip 28->29->30, outer shell rings 30..69 and final pole.
    # Keep transition and all external surfaces in old material; do not
    # infer interface from view-dependent normal or ray type.
    rows=[]
    for k in (28,30):
        v=[o.matrix_world@m.vertices[i].co for i in range(1+k*128,1+(k+1)*128)]
        c=sum(v,Vector((0,0,0)))/len(v)
        rows.append((sum(math.hypot(p.x-c.x,p.z-c.z) for p in v)/len(v),c.y))
    if not (all(.0045<r<.008 for r,y in rows) and .00015<rows[0][1]-rows[1][1]<.002):
        raise ValueError('Surface ring semantics differ from inherited inner rim/collar')
    labels=[int(max(p.vertices)<=3712) for p in m.polygons]
    if sum(labels)!=EXPECTED_INNER_COUNT:raise ValueError('Unexpected inner face-domain count')
    return labels
def guard_cornea(o):
    m=o.data;a=m.attributes.get('D28_OpticalBoundary')
    if not a or a.domain!='FACE' or a.data_type!='INT' or len(o.material_slots)!=3 or any(p.material_index!=x.value for p,x in zip(m.polygons,a.data,strict=True)):
        raise ValueError('Existing FRONT/BACK/COLLAR contract missing')
    for i,ior in ((0,1.376),(1,1.376/1.336)):
        mat=o.material_slots[i].material
        bs=[n for n in mat.node_tree.nodes if n.type=='BSDF_GLASS']
        if len(bs)!=1 or abs(socket(bs[0],'IOR').default_value-ior)>1e-6:raise ValueError('Corneal IOR changed')
def fresnel(n):return ((n-1)/(n+1))**2
def apply_eye_optics(scene,prefix='D210',variant='relative_tissue_fresnel'):
    if not scene.name.startswith('16 |') or variant not in ('relative_tissue_fresnel','inherited_I'):
        raise ValueError('Separate exact scene16 expected')
    targets=[];sources={}
    for side in ('R','L'):
        co=get(scene,prefix,'Corneal shell',side);guard_cornea(co)
        get(scene,prefix,'Pupil baffle',side)
        for role,name in [('sclera','Scleral volume'),('iris','Iris diaphragm')]:
            ob=get(scene,prefix,name,side)
            if set(ob.users_scene)!={scene} or len(ob.material_slots)!=1 or ob.data.attributes.get(TAG):
                raise ValueError('Refusing shared, changed or already-labelled object')
            m=ob.data;topology_closed(m)
            if role=='iris':
                if (len(m.vertices),len(m.polygons))!=(4096,8192) or 'D28_OPTICAL_UV' not in m.uv_layers:
                    raise ValueError('Expected original closed iris annulus and authored optical UV')
                labels=[1]*len(m.polygons)
            else:labels=scleral_domains(ob)
            source=ob.material_slots[0].material;princ(source,OLD[role]);h=graph(source)
            if role in sources and sources[role]!=source:raise ValueError('Unexpected asymmetric source graphs')
            sources[role]=source
            targets.append((ob,role,source,h,labels,geom_stamp(m)))
    out={'variant':variant,'nominal_chamber_n':CHAMBER,
         'scope':'Assign relative tissue dielectric index at tagged immersed surface; no external sclera/cornea/pupil, pigment, roughness, radius, scale change. Native Principled IOR influences the tissue boundary; not a complete physical scattering simulation.',
         'roles':{k:{'old_ior':n,'new_ior':n/CHAMBER,'R0_without_artistic_spec_scale_old':fresnel(n),'R0_without_artistic_spec_scale_new':fresnel(n/CHAMBER)} for k,n in OLD.items()},
         'bindings':[]}
    if variant=='inherited_I':return out
    copies={}
    for role,source in sources.items():
        m=source.copy();m.name=f'D210 | {role} • immersed dielectric n';m.use_fake_user=False
        socket(princ(m,OLD[role]),'IOR').default_value=OLD[role]/CHAMBER
        assert graph(m,True)==graph(source,True),'Unexpected node change beyond one IOR socket'
        copies[role]=m
    staged=[]
    for ob,role,source,h,labels,stamp in targets:
        oldmesh=ob.data;oldbind=(ob.material_slots[0].link,source)
        new=oldmesh.copy();new.name=f'{ob.name} • immersed face domains'
        at=new.attributes.new(TAG,'INT','FACE');at.data.foreach_set('value',labels)
        if role=='sclera':
            new.materials.append(copies[role])
            new.polygons.foreach_set('material_index',labels)
        # Iris has one material slot for the entirety of its closed, aqueous-surrounded surface.
        assert geom_stamp(new)==stamp
        staged.append((ob,role,oldmesh,oldbind,new,labels,stamp,h))
    committed=[]
    try:
        for ob,role,oldmesh,oldbind,new,labels,stamp,h in staged:
            ob.data=new;committed.append((ob,oldmesh,oldbind))
            if role=='sclera':
                for i,material in enumerate((oldbind[1],copies[role])):
                    slot=ob.material_slots[i];slot.link='OBJECT';slot.material=material
            else:
                slot=ob.material_slots[0];slot.link='OBJECT';slot.material=copies[role]
            assert geom_stamp(ob.data)==stamp and graph(oldbind[1])==h
            out['bindings'].append({'object':ob.name,'classification':TAG,'label0_faces':labels.count(0),'label1_faces':labels.count(1),
              'unchanged_geometry_hash':stamp,'new_slots':[(m.link,m.material.name) for m in ob.material_slots],
              'old_graph_sha':h,'new_graph_sha':graph(copies[role])})
    except Exception:
        for ob,m,(link,old) in reversed(committed):
            ob.data=m;slot=ob.material_slots[0]
            if link=='DATA':slot.material=None;slot.link='DATA'
            else:slot.link=link;slot.material=old
        raise
    return out
