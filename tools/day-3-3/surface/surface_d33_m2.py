"""Editable synthetic layered human tissue, not a reconstruction from projected photos.
No file I/O, no external textures, no geometry edits, no eye or groom modifications.
Native material slot and E24 lid group contract; rest positions use model metres.
"""
from collections import defaultdict
from heapq import heappop, heappush
from math import hypot, sqrt, inf
import bpy
import numpy as np

FACE = 'FaceFit and folded lid margins'
SKIN_ROLES = (FACE,'Cranial vault and cervical support','External pinna R','External pinna L','Bust underside closure')
SLOTS = ('skin','vermilion','crease')
DEFAULTS = dict(makeup=1., lip=0.76, shadow=0.64, liner=0.60, blush=0.32,
                warmth=0.50, variation=0.82, micro=0.60, scatter=0.092, rough=0.56)
LIMITS = {k:(0.,1.) for k in DEFAULTS}
LIMITS.update(scatter=(0.,.16),rough=(.44,.68))

def _put(t,sock,val):
    if isinstance(val,bpy.types.NodeSocket):t.links.new(val,sock)
    else:sock.default_value=val

class G:
    def __init__(self,t):self.t=t
    def N(self,typ,label=''):
        n=self.t.nodes.new(typ);n.label=label
        if label:n.width=200
        return n
    def I(self,n,props):
        for k,v in props.items():_put(self.t,n.inputs[k],v)
        return n
    def m(self,op,a,b=None,label=''):
        n=self.N('ShaderNodeMath',label);n.operation=op
        self.I(n,{0:a,**({1:b} if b is not None else {})});return n.outputs[0]
    def v(self,op,a,b=None,label=''):
        n=self.N('ShaderNodeVectorMath',label);n.operation=op
        self.I(n,{0:a,**({1:b} if b is not None else {})});return n.outputs['Value' if op in ('LENGTH','DISTANCE','DOT_PRODUCT') else 'Vector']
    def map(self,a,b,c,d,e,label=''):
        n=self.N('ShaderNodeMapRange',label);n.clamp=True;n.interpolation_type='SMOOTHSTEP'
        self.I(n,{'Value':a,'From Min':b,'From Max':c,'To Min':d,'To Max':e});return n.outputs[0]
    def mix(self,w,a,b,label=''):
        n=self.N('ShaderNodeMixRGB',label);n.use_clamp=False
        self.I(n,{0:w,1:a,2:b});return n.outputs[0]
    def noise(self,p,scale,detail,rough,label):
        n=self.N('ShaderNodeTexNoise',label);self.I(n,{'Vector':p,'Scale':scale,'Detail':detail,'Roughness':rough});return n.outputs['Fac']
    def ellipse(self,p,c,r,label):
        return self.map(self.v('LENGTH',self.v('DIVIDE',self.v('SUBTRACT',p,c),r)),.10,1.0,1.0,0.,label)
    def attr(self,name,kind='Fac'):
        n=self.N('ShaderNodeAttribute',name);n.attribute_name=name;n.attribute_type='GEOMETRY';return n.outputs[kind]
    def layout(self,out):
        depths={}
        def visit(n,d):
            if depths.get(n,-1)>=d:return
            depths[n]=d
            for i in n.inputs:
                for l in i.links:visit(l.from_node,d+1)
        visit(out,0);rows=defaultdict(int)
        for n in self.t.nodes:
            d=depths.get(n,0);n.location=(-248*d,-170*rows[d]);rows[d]+=1

def _params(config):
    v=DEFAULTS|dict(config or {})
    if set(v)!=set(DEFAULTS):raise ValueError('Unknown surface control')
    for k,(lo,hi) in LIMITS.items():
        v[k]=float(v[k])
        if not lo<=v[k]<=hi:raise ValueError(f'Invalid {k}: {v[k]}')
    return v

def _finger_mesh(m):
    return {'vertex_count':len(m.vertices),'loop_count':len(m.loops),'polygon_count':len(m.polygons),'slot_indices':tuple(p.material_index for p in m.polygons)}
def _coords(obj):
    m=obj.data
    V=np.array([obj.matrix_world@v.co for v in m.vertices],dtype=np.float64)
    eval_mesh=obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    try:
        if len(eval_mesh.vertices)!=len(m.vertices) or len(eval_mesh.polygons)!=len(m.polygons):
            raise ValueError(f'Native topology changed by modifier: {obj.name}')
        E=np.array([obj.matrix_world@v.co for v in eval_mesh.vertices],dtype=np.float64)
    finally:
        obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()
    return V,E
def _edges(m,E):
    adj=[[] for _ in E]
    for e in m.edges:
        i,j=e.vertices;w=float(np.linalg.norm(E[i]-E[j]))
        adj[i].append((j,w));adj[j].append((i,w))
    return adj
def _distance(adj,seeds,forbid=(),restrict=None,limit=.025):
    bad=set(forbid);valid=set(restrict) if restrict is not None else None
    d=np.full(len(adj),limit,float);queue=[]
    for i,offset in seeds.items():
        if i not in bad and (valid is None or i in valid):
            d[i]=offset;heappush(queue,(offset,int(i)))
    while queue:
        v,i=heappop(queue)
        if v>d[i]+1.e-12:continue
        for j,w in adj[i]:
            t=v+w
            if j in bad or (valid is not None and j not in valid) or t>=d[j] or t>=limit:continue
            d[j]=t;heappush(queue,(t,j))
    return d

def _group(obj,name):
    g=obj.vertex_groups.get(name)
    if g is None:raise ValueError(f'Missing E24 carrier group {name}')
    ids={v.index for v in obj.data.vertices if any(q.group==g.index and q.weight>.1 for q in v.groups)}
    if not ids:raise ValueError(f'Empty E24 carrier group {name}')
    return ids

def _fields(obj,prefix,face):
    m=obj.data;V,E=_coords(obj);N=len(V);all_fields={'SkinRest':V.astype(np.float32)}
    if not face:
        all_fields.update(LipD=np.zeros(N),UpperD=np.full(N,.025),LowerD=np.full(N,.025),LinerD=np.full(N,.025),LinerT=np.zeros(N))
        return all_fields,{}
    adj=_edges(m,E)
    region=[{i for p in m.polygons if p.material_index==k for i in p.vertices} for k in range(3)]
    interface=region[0]&region[1]
    if len(interface)<4 or len(region[1])<20 or len(region[2])<4:raise ValueError('Native lip slot boundary missing')
    lipdist=_distance(adj,{i:0. for i in interface},restrict=region[1]|region[2],limit=.020)
    lipdist[list(set(range(N))-(region[1]|region[2]))]=0.
    stats={'lip_boundary_vertices':len(interface),'vermilion_vertices':len(region[1]),'crease_vertices':len(region[2]),'lip_distance_max_m':float(lipdist.max())}
    U=np.full(N,.025);L=U.copy();D=U.copy();T=np.zeros(N)
    for side in ('R','L'):
        get=lambda n:_group(obj,f'E24 {side} | {n}')
        rim,ex,canthi,up1,up2,lo1,lo2,contact=[get(k) for k in ('rim','first_exterior','canthi','upper_ring1','upper_ring2','lower_ring1','lower_ring2','contact_ring2')]
        if len(canthi)!=2 or not (rim.isdisjoint(ex) and ex.isdisjoint(contact)):raise ValueError('Unexpected E24 group overlap')
        ids=np.asarray(sorted(ex));rids=np.asarray(sorted(rim));u=np.asarray(sorted(up1));l=np.asarray(sorted(lo1))
        # Locate nearest rim on actual evaluated head. Seed only true exterior,
        # preserve contact/rim and don't color inside the ocular aperture.
        rr=rids[np.argmin(np.linalg.norm(E[ids,None,:]-E[rids][None,:,:],axis=2),axis=1)]
        ud=np.min(np.linalg.norm(E[rr,None,:]-E[u][None,:,:],axis=2),axis=1)
        ld=np.min(np.linalg.norm(E[rr,None,:]-E[l][None,:,:],axis=2),axis=1)
        upper=set(ids[(ud<ld)&~np.isin(rr,list(canthi))].tolist());lower=set(ids[(ud>=ld)&~np.isin(rr,list(canthi))].tolist())
        if len(upper)<15 or len(lower)<15:raise ValueError(f'Cannot resolve exterior E24 lid arcs {side}')
        inside=rim|up1|up2|lo1|lo2|contact
        udist=_distance(adj,{i:0. for i in upper},forbid=inside|lower)
        ldist=_distance(adj,{i:0. for i in lower},forbid=inside|upper)
        # Rim is a separate surface; a material liner on it could counterfeit
        # aperture/catchlight. All contact/rim vertices keep zero liner.
        # Use soft distance offsets at the first exterior to taper canthi.
        ends=np.asarray(list(canthi));xx=abs(E[ends,0]);xmin,xmax=float(xx.min()),float(xx.max())
        along=np.clip((np.abs(E[:,0])-xmin)/(xmax-xmin),0,1)
        # Thin central-to-outer upper band, taper both anatomical corners.
        peak=np.clip((along-.08)/.25,0,1)*np.clip((1.-along)/.095,0,1)
        peak *= .72+.28*along
        offsets={i:float((1.-peak[i])*.0016) for i in upper}
        ldye=_distance(adj,offsets,forbid=inside|lower,limit=.025)
        proj=(ldye<D)
        T[proj]=peak[proj]
        D=np.minimum(D,ldye);U=np.minimum(U,udist);L=np.minimum(L,ldist)
        stats[side]={'upper_exterior':len(upper),'lower_exterior':len(lower),'contact_or_rim_vertices_excluded':len(inside),
                     'upper_seed_max_m':max(float(udist[i]) for i in upper),'min_contact_liner_distance_m':float(ldye[list(inside)].min()),
                     'liner_seed_peak':float(peak[list(upper)].max()),'canthal_count':len(canthi)}
    all_fields.update(LipD=lipdist,UpperD=U,LowerD=L,LinerD=D,LinerT=T)
    return all_fields,stats

def _write_fields(obj,prefix,fields):
    m=obj.data
    for name,value in fields.items():
        key=prefix+'_'+name
        if m.attributes.get(key):raise ValueError(f'Field exists; do not overwrite {key}')
        dtype='FLOAT_VECTOR' if value.ndim==2 else 'FLOAT'
        f=m.attributes.new(key,dtype,'POINT')
        f.data.foreach_set('vector' if dtype=='FLOAT_VECTOR' else 'value',np.asarray(value,dtype=np.float32).reshape(-1))
    m.update()

CONTROL_NAMES = {
 'makeup':'00 Makeup master / 0 = base tissue',
 'lip':'01 Lip pigment • soft rose day',
 'shadow':'02 Eyelid pigment',
 'liner':'03 Fine upper lash edge',
 'blush':'04 Soft malar tint',
 'warmth':'05 Natural warmth',
 'variation':'06 Pigment variation',
 'micro':'07 Microrelief',
 'scatter':'08 SSS weight',
 'rough':'09 Surface roughness',
}
def _controls(prefix,params):
    name=prefix+' | Makeup and tissue controls'
    if bpy.data.node_groups.get(name):raise ValueError(f'Control group exists: {name}; use setter')
    t=bpy.data.node_groups.new(name,'ShaderNodeTree');out=t.nodes.new('NodeGroupOutput');out.location=(320,0)
    for i,(k,label) in enumerate(CONTROL_NAMES.items()):
        s=t.interface.new_socket(name=k,in_out='OUTPUT',socket_type='NodeSocketFloat')
        n=t.nodes.new('ShaderNodeValue');n.name=label;n.label=label;n.width=255;n.outputs[0].default_value=params[k];n.location=(0,-85*i)
        t.links.new(n.outputs[0],out.inputs[k])
    t['D33_surface_controls']=True;t['preset']='Soft rose / warm day; generic artistic hypothesis; not calibrated or extracted from a source'
    return t

def _tissue(prefix,ctrl):
    t=bpy.data.node_groups.new(prefix+' | Layered living tissue','ShaderNodeTree')
    for name in ('Vermilion role','Crease role'):
        q=t.interface.new_socket(name=name,in_out='INPUT',socket_type='NodeSocketFloat');q.default_value=0.;q.min_value=0.;q.max_value=1.
    for name,typ in (('BSDF','NodeSocketShader'),('Pigment','NodeSocketColor'),('Roughness','NodeSocketFloat'),('Makeup mask','NodeSocketFloat')):
        t.interface.new_socket(name=name,in_out='OUTPUT',socket_type=typ)
    g=G(t);m=g.m;v=g.v;S=g.map;e=g.ellipse
    gi=g.N('NodeGroupInput');go=g.N('NodeGroupOutput');cg=g.N('ShaderNodeGroup','Shared editable base + makeup controls');cg.node_tree=ctrl
    C=cg.outputs;P=g.attr(prefix+'_SkinRest','Vector');z=g.N('ShaderNodeSeparateXYZ','Anchored rest coordinate');g.I(z,{'Vector':P})
    lipd=g.attr(prefix+'_LipD');upperd=g.attr(prefix+'_UpperD');lowerd=g.attr(prefix+'_LowerD');linerd=g.attr(prefix+'_LinerD');linert=g.attr(prefix+'_LinerT')
    verm=gi.outputs['Vermilion role'];crease=gi.outputs['Crease role']
    lip=m('MULTIPLY',S(lipd,0.,.00205,0.,1.,'M2: softly feather true vermilion boundary'),verm)
    upper=S(upperd,.0002,.0068,1.,0.,'Soft upper-lid tissue field')
    lower=S(lowerd,.0004,.0038,1.,0.,'Soft lower-lid tissue field')
    peri=m('MAXIMUM',upper,m('MULTIPLY',lower,.65))
    cheek=m('MAXIMUM',*[e(P,(x,-.041,-.005),(.037,.028,.026),'Native malar region, broad not contour') for x in (-.046,.044)])
    forehead=e(P,(.0,-.041,.056),(.050,.034,.033),'Forehead tissue')
    nose=e(P,(0.,-.061,.004),(.020,.025,.025),'Nose sebaceous T-zone')
    tzone=m('MAXIMUM',nose,m('MULTIPLY',forehead,.80))
    chin=e(P,(.001,-.043,-.063),(.028,.026,.018),'Chin tissue')
    ears=m('MAXIMUM',*[e(P,(x,.038,.006),(.017,.024,.034),'Sparse pinna warmth') for x in (-.084,.084)])
    # Natural diffuse pigmentation. Two separate spatial scales with narrow amplitude,
    # no normals/light vectors, no direct shadows, no baked marks.
    base=g.mix(C['warmth'],(.425,.282,.229,1),(.466,.286,.213,1),'Warm-neutral living body albedo prior')
    broad=g.noise(P,73,2,.56,'Broad ~13.7 mm pigment domains')
    medium=g.noise(P,189,2,.53,'Finer ~5.3 mm diffuse variation')
    broadf=m('MULTIPLY',C['variation'],m('MULTIPLY',broad,.20))
    body=g.mix(broadf,base,(.51,.324,.267,1),'Diffuse patch-to-patch variation')
    reddish=m('MULTIPLY',C['variation'],m('MAXIMUM',m('MULTIPLY',cheek,.24),m('MAXIMUM',m('MULTIPLY',nose,.19),m('MULTIPLY',ears,.21))))
    body=g.mix(reddish,body,(.49,.239,.181,1),'Subtle perfusion pigment not shadow')
    finer=m('MULTIPLY',C['variation'],m('MULTIPLY',medium,.11))
    body=g.mix(finer,body,(.395,.247,.213,1),'Fine low-amplitude natural variability')
    body=g.mix(m('MULTIPLY',peri,.105),body,(.414,.223,.181,1),'Thin pink periocular tissue')
    # Natural vermilion and cosmetic pigment: separate, within native margin only.
    lip_noise=g.noise(v('MULTIPLY',P,(1080,465,240)),1,2,.56,'Lip longitudinal micro-structure')
    lip_tone=g.mix(m('MULTIPLY',lip_noise,.16),(.366,.151,.126,1),(.31,.094,.084,1),'Natural red vermilion mix')
    # Use model lip z only within native role; no external painted contour.
    upperlip=S(z.outputs['Z'],-.046,-.036,0,1,'Local upper/lower vermilion separation')
    lip_tone=g.mix(m('MULTIPLY',upperlip,.20),lip_tone,(.30,.117,.103,1),'Natural upper lip slightly deeper')
    pigment=g.mix(m('MULTIPLY',lip_noise,.18),(.367,.123,.110,1),(.337,.091,.080,1),'M2: muted rose-brick pigment (no hue calibration)')
    lip_color=g.mix(m('MULTIPLY',C['makeup'],C['lip']),lip_tone,pigment,'Optional lip color, not new lip geometry')
    pigment=g.mix(lip,body,lip_color,'Actual vermilion role + feathered border')
    pigment=g.mix(m('MULTIPLY',crease,.68),pigment,(.179,.053,.041,1),'Native closed crease tissue (not black outline)')
    # Independent optional makeup layers. Shadow is pigment only: no shader ray/normal
    # dependence, external brow paint, fixed light, black aperture overlay or wing.
    blush=m('MULTIPLY',C['makeup'],m('MULTIPLY',C['blush'],m('MULTIPLY',cheek,.34)))
    pigment=g.mix(blush,pigment,(.51,.204,.155,1),'Soft malar rose, no contour')
    lidcoat=m('MULTIPLY',C['makeup'],m('MULTIPLY',C['shadow'],m('ADD',m('MULTIPLY',S(upperd,.0002,.00865,1.,0.,'M2: wider soft upper lid pigment on actual E24 field'),.85),m('MULTIPLY',lower,.16))))
    lidcoat=m('MULTIPLY',lidcoat,m('SUBTRACT',1.,lip))
    pigment=g.mix(lidcoat,pigment,(.302,.112,.103,1),'M2: soft rose-warm eyelid pigment')
    lined=S(linerd,.00004,.00112,1.,0.,'Fine upper lash-edge width')
    eyeliner=m('MULTIPLY',C['makeup'],m('MULTIPLY',C['liner'],m('MULTIPLY',lined,m('ADD',.55,m('MULTIPLY',linert,.45)))))
    pigment=g.mix(eyeliner,pigment,(.078,.027,.021,1),'Restrained upper-lash edge, no inner aperture mask')
    # Multiscale physical roughness; soft lip sheen changes with the key.
    rr=g.noise(P,667,2,.60,'~1.50 mm sebaceous variation')
    rough=m('ADD',C['rough'],m('MULTIPLY',m('SUBTRACT',rr,.50),.15))
    rough=m('SUBTRACT',rough,m('MULTIPLY',tzone,.083))
    rough=m('ADD',rough,m('MULTIPLY',cheek,.035))
    rough=m('ADD',rough,m('MULTIPLY',peri,.035))
    rough=m('SUBTRACT',rough,m('MULTIPLY',chin,.022))
    liprough=m('SUBTRACT',.563,m('MULTIPLY',lip_noise,.105))
    liprough=m('SUBTRACT',liprough,m('MULTIPLY',m('MULTIPLY',C['makeup'],C['lip']),.015))
    # Interpolate roughness using real mask, not a fake gloss highlight map.
    rough=m('ADD',m('MULTIPLY',rough,m('SUBTRACT',1.,lip)),m('MULTIPLY',liprough,lip))
    rough=m('ADD',rough,m('MULTIPLY',lidcoat,.045))
    rough=m('ADD',rough,m('MULTIPLY',crease,.055));rough=m('MINIMUM',m('MAXIMUM',rough,.35),.71)
    # Pore depressions + fine body breakup. Sparse localized pore field in world
    # model metres, anisotropic lip texture; no displacement or silhouettes.
    warp=g.noise(P,1020,2,.57,'~1mm micro distribution')
    vn=g.N('ShaderNodeTexVoronoi','~0.42 mm pore spacing');vn.feature='F1';vn.distance='EUCLIDEAN'
    g.I(vn,{'Vector':P,'Scale':2380.,'Randomness':1.})
    pits=S(vn.outputs['Distance'],.075,.30,1.,0.,'Rounded pore depressions, not speckled albedo')
    pits=m('MULTIPLY',pits,S(warp,.28,.75,.30,1.,'Irregular pore population'))
    fine=g.noise(P,6100,2,.55,'~0.16 mm fine relief')
    skin_height=m('SUBTRACT',m('MULTIPLY',fine,.48),m('MULTIPLY',pits,.62))
    skin_height=m('MULTIPLY',skin_height,m('ADD',.48,m('MULTIPLY',tzone,.45)))
    skin_height=m('MULTIPLY',skin_height,m('SUBTRACT',1.,m('MULTIPLY',peri,.75)))
    lip_height=m('MULTIPLY',lip_noise,.70)
    height=m('ADD',m('MULTIPLY',skin_height,m('SUBTRACT',1.,lip)),m('MULTIPLY',lip_height,lip))
    bump=g.N('ShaderNodeBump','Subtle 24μm native metric bump, no displacement')
    g.I(bump,{'Height':height,'Strength':m('MULTIPLY',C['micro'],.48),'Distance':.000024})
    sss=m('ADD',C['scatter'],m('ADD',m('MULTIPLY',lip,.045),m('MULTIPLY',ears,.023)))
    sss=m('MINIMUM',sss,.18)
    bs=g.N('ShaderNodeBsdfPrincipled','Skin dielectric + shallow regional SSS')
    g.I(bs,{'Base Color':pigment,'Roughness':rough,'Normal':bump.outputs['Normal'],'IOR':1.43,
            'Specular IOR Level':.40,'Metallic':0.,'Subsurface Weight':sss,
            'Subsurface Radius':(1.,.46,.27),'Subsurface Scale':.0010,
            'Coat Weight':0.})
    g.I(go,{'BSDF':bs.outputs['BSDF'],'Pigment':pigment,'Roughness':rough,
            'Makeup mask':m('MAXIMUM',m('MAXIMUM',blush,lidcoat),m('MAXIMUM',eyeliner,m('MULTIPLY',lip,m('MULTIPLY',C['makeup'],C['lip']))))})
    g.layout(go);return t

def _material(prefix,tree,role):
    mat=bpy.data.materials.new(f'{prefix} | layered tissue | {role}');mat.use_nodes=True;mat.node_tree.nodes.clear()
    g=G(mat.node_tree);sink=g.N('ShaderNodeOutputMaterial')
    n=g.N('ShaderNodeGroup','Shared living tissue; enter group for master controls');n.node_tree=tree;n.name='Layered tissue'
    g.I(n,{'Vermilion role':float(role=='vermilion'),'Crease role':float(role=='crease')})
    g.I(sink,{'Surface':n.outputs['BSDF']});g.layout(sink);mat.diffuse_color=(.43,.27,.21,1)
    return mat

def set_makeup(prefix,value):
    t=bpy.data.node_groups.get(prefix+' | Makeup and tissue controls')
    if not t or not t.get('D33_surface_controls'):raise ValueError('No D33 controls')
    if not 0<=value<=1:raise ValueError('Master range is 0..1')
    t.nodes[CONTROL_NAMES['makeup']].outputs[0].default_value=float(value)

def set_control(prefix,key,value):
    if key not in CONTROL_NAMES:raise ValueError(key)
    lo,hi=LIMITS[key]
    if not lo<=value<=hi:raise ValueError(key)
    t=bpy.data.node_groups.get(prefix+' | Makeup and tissue controls')
    if not t or not t.get('D33_surface_controls'):raise ValueError('No D33 controls')
    t.nodes[CONTROL_NAMES[key]].outputs[0].default_value=float(value)

def apply_surface(scene,prefix,config=None):
    """Layer on scene-exclusive objects/meshes. Caller controls file save.
    Recompute E24 and vermilion topology-bound fields from actual frozen carrier.
    No Mesh position/index/shape/UV edits. Any shared IDs are a blocking contract
    violation: do not auto-copy or overwrite historical geometry/material data.
    """
    if not scene.name.startswith('19 |'):raise ValueError('Apply only to new editable scene 19, never historical scene')
    params=_params(config);bpy.context.window.scene=scene;bpy.context.view_layer.update()
    objs=[]
    for suffix in SKIN_ROLES:
        obj=scene.objects.get(prefix+' | '+suffix)
        if obj is None or obj.type!='MESH':raise ValueError('Missing role '+suffix)
        if len(obj.users_scene)!=1 or obj.users_scene[0]!=scene or obj.data.users!=1:
            raise ValueError(f'Shared historical carrier: {obj.name}')
        expected=SLOTS if suffix==FACE else ('skin',)
        if len(obj.material_slots)!=len(expected):raise ValueError(f'Unexpected slot contract {obj.name}')
        for i,k in enumerate(expected):
            if not obj.material_slots[i].material or obj.material_slots[i].material.name!=f'D27 | tissue | {k}':
                raise ValueError(f'Unexpected pre-existing material slot {obj.name}:{i}')
        objs.append((suffix,obj,expected))
    # Compute all before writing: fail safely on topology contract.
    fields=[]
    for suffix,obj,expected in objs:
        fs,stat=_fields(obj,prefix,suffix==FACE)
        if any(obj.data.attributes.get(prefix+'_'+n) for n in fs):raise ValueError('Native fields exist')
        fields.append((suffix,obj,expected,fs,stat))
    ctrl=_controls(prefix,params);tree=_tissue(prefix,ctrl);mats={k:_material(prefix,tree,k) for k in SLOTS}
    report={'scene':scene.name,'prefix':prefix,'control_group':ctrl.name,'tissue_group':tree.name,'controls':params,'objects':{}}
    for suffix,obj,expected,fs,stat in fields:
        f=_finger_mesh(obj.data);_write_fields(obj,prefix,fs)
        for i,k in enumerate(expected):
            slot=obj.material_slots[i];slot.link='OBJECT';slot.material=mats[k]
        if f!=_finger_mesh(obj.data):raise RuntimeError('Topology or indices changed unexpectedly')
        report['objects'][suffix]={'mesh':obj.data.name,'slots':[slot.material.name for slot in obj.material_slots],'fields':[prefix+'_'+n for n in fs],'mask_stats':stat,'vertices':f['vertex_count'],'polygons':f['polygon_count']}
    return report
