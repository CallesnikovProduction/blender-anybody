"""Weld only verified coincident boundary pairs on two native skin carriers.

Existing face/support parent triangles, shape key fields, point data, materials
and strand attachment provenance are retained. No photograph data. The control
uses natural vertex/corner shading rather than a painted normal mask.
"""
from __future__ import annotations
import collections, hashlib, json
import bpy, numpy as np
from mathutils.kdtree import KDTree

FACE='FaceFit and folded lid margins'
SUPPORT='Cranial vault and cervical support'
def _coords(m):return np.array([tuple(v.co) for v in m.vertices],dtype=np.float32)
def _tris(m):
    t=np.asarray([tuple(p.vertices) for p in m.polygons],dtype=np.int32)
    assert t.shape==(len(m.polygons),3)
    return t
def _edges(t):
    return collections.Counter(tuple(sorted((int(row[i]),int(row[(i+1)%3])))) for row in t for i in range(3))
def _boundary(t):return sorted({v for e,n in _edges(t).items() if n==1 for v in e})
def _sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def _val(a):
    prop={'FLOAT':'value','FLOAT_VECTOR':'vector','BYTE_COLOR':'color_srgb','FLOAT_COLOR':'color','INT':'value','BOOLEAN':'value'}[a.data_type]
    return prop,np.asarray([getattr(v,prop) if prop=='value' else tuple(getattr(v,prop)) for v in a.data])
def _assign(a,prop,z):
    for v,x in zip(a.data,z):setattr(v,prop,x.item() if x.ndim==0 else tuple(x))
def _mesh(o):return o.data
def apply_unified(scene,prefix='D43',config=None):
    cfg=config or {};assert scene.name.startswith('30 |')
    bpy.context.window.scene=scene;bpy.context.view_layer.update()
    f,s=[scene.objects[prefix+' | '+r] for r in (FACE,SUPPORT)]
    a,b=f.data,s.data; assert a.users==b.users==1 and f.users_scene==(scene,) and s.users_scene==(scene,) or (a.users==b.users==1 and set(f.users_scene)==set(s.users_scene)=={scene})
    assert np.allclose(np.asarray(f.matrix_world),np.eye(4),rtol=0,atol=1e-12) and np.allclose(np.asarray(s.matrix_world),np.eye(4),rtol=0,atol=1e-12)
    assert not f.modifiers and not s.modifiers and not a.uv_layers and not b.uv_layers
    va,vb=_coords(a),_coords(b);ta,tb=_tris(a),_tris(b);na,nb=len(va),len(vb)
    assert np.all(np.asarray([p.use_smooth for p in a.polygons])) and np.all(np.asarray([p.use_smooth for p in b.polygons]))
    ba,bb=_boundary(ta),_boundary(tb);kd=KDTree(len(bb))
    for j in bb:kd.insert(vb[j],j)
    kd.balance(); pairs=[]
    for i in ba:
        _,j,d=kd.find(va[i])
        if d<=cfg.get('weld_tolerance_m',1e-6):pairs.append((i,j,float(d)))
    assert len(pairs)==cfg.get('expected_pairs',36) and len({p[1] for p in pairs})==len(pairs)
    ma=np.arange(na,dtype=np.int32);mb=np.full(nb,-1,dtype=np.int32)
    for i,j,_ in pairs:mb[j]=i
    keep=np.flatnonzero(mb<0);mb[keep]=na+np.arange(len(keep))
    P=np.concatenate([va,vb[keep]],axis=0);T=np.concatenate([ta,mb[tb]],axis=0);nf=len(ta)
    assert len({tuple(sorted(x)) for x in T})==len(T) and all(len(set(x))==3 for x in T)
    ea,eb,et=_edges(ta),_edges(tb),_edges(T); assert max(et.values())<=2
    seam=set(i for i,j,_ in pairs); expected_seam={e for e,n in ea.items() if n==1 and set(e)<=seam}
    assert len(expected_seam)==len(pairs) and all(et[e]==2 for e in expected_seam)
    mapped_support_boundary={tuple(sorted(map(int,mb[list(e)]))) for e,n in eb.items() if n==1}
    assert expected_seam<=mapped_support_boundary
    assert sum(v==1 for v in et.values())==sum(v==1 for v in ea.values())+sum(v==1 for v in eb.values())-2*len(expected_seam)
    # Inherited triangle order is immutable. Check oriented edge consistency on welded ring.
    directed=collections.Counter((int(row[k]),int(row[(k+1)%3])) for row in T for k in range(3))
    assert all(directed[e]==directed[e[::-1]]==1 for e in expected_seam)
    keysA,keysB=a.shape_keys.key_blocks,b.shape_keys.key_blocks; kn=list(keysA.keys());assert set(keysB.keys())<=set(kn)
    def keyarray(K,n):return np.asarray([tuple(x.co) for x in K[n].data],dtype=np.float32)
    keydata=[]; seam_error={}
    for n in kn:
        ka=keysA[n]; kb=keysB.get(n)
        assert ka.relative_key.name=='Basis' and not ka.vertex_group and not ka.mute
        if kb:assert kb.relative_key.name=='Basis' and kb.value==ka.value and not kb.vertex_group and not kb.mute
        A=keyarray(keysA,n);B=keyarray(keysB,n if kb else 'Basis')
        err=max(float(np.linalg.norm(A[i]-B[j])) for i,j,_ in pairs);assert err<=cfg.get('weld_tolerance_m',1e-6)
        seam_error[n]=err; keydata.append((n,np.concatenate([A,B[keep]]),ka.value,ka.slider_min,ka.slider_max,ka.interpolation))
    # Copy native persistent point attributes, verifying seam agreement.
    attrs={};errs={}
    for x in a.attributes:
        if x.name.startswith('.') or x.name in ('position','material_index','sharp_edge','sharp_face'):continue
        y=b.attributes.get(x.name);assert x.domain=='POINT' and y and y.domain=='POINT' and x.data_type==y.data_type
        p,A=_val(x);_,B=_val(y)
        ex=np.max(np.abs(A[[i for i,j,d in pairs]].astype(float)-B[[j for i,j,d in pairs]].astype(float)))
        assert ex<= (cfg.get('weld_tolerance_m',1e-6) if x.data_type=='FLOAT_VECTOR' else 1e-8)
        attrs[x.name]=(x.data_type,p,np.concatenate([A,B[keep]]));errs[x.name]=float(ex)
    assert len(attrs)==len([x for x in b.attributes if not x.name.startswith('.') and x.name not in ('position','material_index','sharp_edge','sharp_face')])
    mats=[(x.link,x.material) for x in f.material_slots]; fallback=list(a.materials); old_active=f.active_shape_key_index; old_group=f.vertex_groups.active_index; assert len(fallback)==3 and b.materials[0]==fallback[0]; assert len(mats)==3 and len(s.material_slots)==1 and s.material_slots[0].material==mats[0][1]
    material_idx=np.concatenate([np.asarray([p.material_index for p in a.polygons],int),np.asarray([p.material_index for p in b.polygons],int)])
    # Explicit stable edge/corner arrays; no hash-order replay ambiguity.
    E=np.asarray(sorted(et),dtype=np.int32); ei={tuple(e):i for i,e in enumerate(E)}
    LE=np.asarray([ei[tuple(sorted((int(row[k]),int(row[(k+1)%3]))))] for row in T for k in range(3)],dtype=np.int32)
    m=bpy.data.meshes.new(prefix+' | Unified continuous skin carrier')
    m.vertices.add(len(P));m.vertices.foreach_set('co',P.ravel())
    m.edges.add(len(E));m.edges.foreach_set('vertices',E.ravel())
    m.loops.add(T.size);m.loops.foreach_set('vertex_index',T.ravel());m.loops.foreach_set('edge_index',LE)
    m.polygons.add(len(T));m.polygons.foreach_set('loop_start',3*np.arange(len(T),dtype=np.int32))
    m.update(calc_edges=False,calc_edges_loose=True);assert not m.validate(verbose=False,clean_customdata=False)
    assert np.array_equal(np.asarray([tuple(x.vertices) for x in m.edges]),E) and np.array_equal(_tris(m),T)
    assert np.array_equal(np.asarray([x.edge_index for x in m.loops]),LE)
    for mat in fallback:m.materials.append(mat)
    for k,p in enumerate(m.polygons):p.material_index=int(material_idx[k]);p.use_smooth=True;p.select=(a.polygons[k].select if k<nf else b.polygons[k-nf].select)
    for k,v in enumerate(m.vertices):v.select=(a.vertices[k].select if k<na else b.vertices[keep[k-na]].select)
    edgeprops={}
    for old,mp in ((a,ma),(b,mb)):
        for e in old.edges:
            q=tuple(sorted(map(int,mp[list(e.vertices)])))
            prior=edgeprops.get(q,(False,False,False))
            edgeprops[q]=(prior[0] or e.use_edge_sharp,prior[1] or e.use_seam,prior[2] or e.select)
    for e in m.edges:
        q=tuple(sorted(e.vertices));sharp,uvseam,sel=edgeprops[q];e.use_edge_sharp=(sharp and q not in expected_seam);e.use_seam=(uvseam and q not in expected_seam);e.select=sel
    for name,(typ,prop,z) in attrs.items():
        x=m.attributes.new(name,typ,'POINT');_assign(x,prop,z);_,read=_val(x)
        assert np.allclose(read,z,rtol=0,atol=1e-8)
    if a.color_attributes.active_color:m.color_attributes.active_color=m.color_attributes[a.color_attributes.active_color.name]
    # Preserve group weights from both roles, explicitly remapping welded indices.
    groups={}
    for old,mp in ((f,ma),(s,mb)):
        for g in old.vertex_groups:
            rr=groups.setdefault(g.name,[g.lock_weight,{}]);assert rr[0]==g.lock_weight
            for v in old.data.vertices:
                for ge in v.groups:
                    if ge.group==g.index:
                        i=int(mp[v.index]);assert i not in rr[1] or abs(rr[1][i]-ge.weight)<=1e-8;rr[1][i]=ge.weight
    olda,oldb=a,b;f.data=m
    for x,(link,mat) in zip(f.material_slots,mats):x.link=link;x.material=mat
    f.vertex_groups.clear()
    for name,(lock,weights) in groups.items():
        g=f.vertex_groups.new(name=name);g.lock_weight=lock
        for i,w in weights.items():g.add([i],w,'REPLACE')
    f.vertex_groups.active_index=old_group
    for n,K,value,mi,ma_,inter in keydata:
        k=f.shape_key_add(name=n,from_mix=False);k.data.foreach_set('co',K.ravel());k.value=value;k.slider_min=mi;k.slider_max=ma_;k.interpolation=inter
    for k in m.shape_keys.key_blocks:k.relative_key=m.shape_keys.key_blocks['Basis']
    m.vertices.foreach_set('co',P.ravel());m.update(calc_edges=False);f.active_shape_key_index=old_active
    assert not m.has_custom_normals
    # Native curve body and all attachment data are preserved; only host address is changed.
    groom={}
    for o in scene.objects:
        if o.type!='CURVES':continue
        d=o.data;assert d.users==1
        tri=d.attributes.get('d33_attach_triangle');owner=d.attributes.get('d33_attach_owner')
        if not tri:continue
        oldtri=np.asarray([v.value for v in tri.data],dtype=np.int32)
        owners=np.asarray([v.value for v in owner.data],dtype=np.int32) if owner else np.zeros(len(oldtri),np.int32)
        assert np.all(np.isin(owners,[0,1])) and np.all((oldtri>=0)&(oldtri<np.where(owners==0,len(ta),len(tb))))
        newtri=oldtri+owners*nf;tri.data.foreach_set('value',newtri)
        if owner:owner.data.foreach_set('value',np.zeros(len(owners),dtype=np.int32))
        assert np.array_equal(np.asarray([v.value for v in tri.data]),newtri)
        o['d43_attachment_schema']='unified native ordered parent triangles, owner zero'
        o['d43_attachment_carrier']=f.name
        o['d43_attachment_topology_sha256']=_sha(T)
        groom[o.name.split(' | ',1)[-1]]={'old_owner':owners.tolist(),'old_triangle':oldtri.tolist(),'new_triangle':newtri.tolist(),'bary_unchanged':True}
    # Remove only the isolated support object. Its original historical scene is unaffected.
    assert set(s.users_scene)=={scene}
    bpy.data.objects.remove(s,do_unlink=True)
    for old in (olda,oldb):
        if old.users==0:bpy.data.meshes.remove(old)
    bpy.context.view_layer.update()
    assert len(m.vertices)==len(P) and np.array_equal(_tris(m),T)
    return {'schema':'unified-skin-v1','roles':{FACE:{'old_vertex_to_unified':list(range(na)),'old_triangle_to_unified':list(range(len(ta))),'old_loop_to_unified':list(range(ta.size))},SUPPORT:{'old_vertex_to_unified':mb.tolist(),'old_triangle_to_unified':(nf+np.arange(len(tb))).tolist(),'old_loop_to_unified':(ta.size+np.arange(tb.size)).tolist()}},'seam_pairs':[{'face':i,'support':j,'unified':i,'base_error_m':d} for i,j,d in pairs],'seam_key_error_m':seam_error,'point_attribute_max_error':errs,'unified_triangles':T.tolist(),'ordered_edges':E.tolist(),'loop_edge_index':LE.tolist(),'counts':{'vertices':len(P),'triangles':len(T),'edges':len(E),'welded':len(pairs),'boundary_edges':sum(v==1 for v in et.values())},'groom':groom,'normal_mode':'native automatic, no custom normals'}
