import bpy,sys,numpy as np
from pathlib import Path
from mathutils.kdtree import KDTree
for parent in Path(__file__).resolve().parents:
    for p in (parent/'day-3-6/surface',parent/'repo/tools/day-3-6/surface'):
        if (p/'surface_d36.py').is_file():sys.path.insert(0,str(p));break
    else:continue
    break
from surface_d36 import _mapping,_transfer,_identity,_field_check,_read_mesh,_color,_region,_quant,_read,_finger,_h,m2,FIELDS
OLD=('D33','D34','D36');NKEY='D36 | Neutral tissue continuity';PKEY='D36 | Gentle purse • static pose'

def _fp(o):return (_finger(o),tuple((k,_h(_read(o,'D36',k))) for k in FIELDS))
def _key_world(o,k):
    q=o.data.shape_keys.key_blocks[k];a=np.asarray([v.co[:] for v in q.data],dtype=float);b=np.asarray([v.co[:] for v in q.relative_key.data],dtype=float)
    assert not q.vertex_group and not q.mute
    return (a-b)@np.asarray(o.matrix_world.to_3x3(),dtype=float).T

def _pose_guard(o,base,nd,pd,rows,attrs,protected,field_key,field_delta):
    t=o.data.shape_keys.key_blocks;nk,pk=t[NKEY],t[PKEY];zk=t[field_key] if field_key else None;assert nk.value==1 and pk.value==0
    original=(nk.value,pk.value,zk.value if zk else 0.);B=_transfer(base,rows);N=_transfer(nd,rows);P=_transfer(pd,rows)
    Z=np.zeros_like(B) if field_delta is None else np.asarray(field_delta,dtype=float)
    assert bool(field_key)==(field_delta is not None) and Z.shape==B.shape and np.isfinite(Z).all() and np.all(Z[protected]==0.)
    tri=np.asarray([p.vertices[:] for p in o.data.polygons],dtype=np.int64);assert tri.shape[1]==3;mat=np.asarray([p.material_index for p in o.data.polygons]);r=_region(o);edge=sorted(r[0]&r[1]);skinonly=sorted(set(range(len(rows)))-(r[1]|r[2]));out=[]
    states=[(1.,0.,0.)]
    if zk:states +=[(1.,0.,.5),(1.,0.,1.)]
    z=original[2];states +=[(0.,0.,z),(.5,0.,z),(1.,0.,z),(1.,.5,z),(1.,1.,z),(1.,0.,z)]
    try:
        for n,p,v in states:
            nk.value=n;pk.value=p
            if zk:zk.value=v
            bpy.context.view_layer.update();_,Q=m2._coords(o);expect=B+(n-1.)*N+p*P+v*Z
            err=float(np.max(np.linalg.norm(Q-expect,axis=1)));assert err<=2e-7,(n,p,v,'native planned world pose error',err)
            assert np.max(np.linalg.norm(Q[protected]-B[protected],axis=1))<=2e-7,'E24 geometry moved'
            ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get());M=ev.to_mesh()
            try:
                for name,ar in attrs.items():
                    for pre in (*OLD,'D38'):assert np.array_equal(_read_mesh(M,pre,name),ar) if pre in ('D36','D38') else np.array_equal(_read_mesh(M,pre,name),_read(o,pre,name)),(pre,name,n,p,v,'evaluated field drift')
            finally:ev.to_mesh_clear()
            gd=m2._distance(m2._edges(o.data,Q),{i:0. for i in edge},restrict=r[1]|r[2],limit=.020);gd[skinonly]=0.;d=np.abs(gd.astype(np.float32)-attrs['LipD'])
            motion=np.linalg.norm(Q-B,axis=1);hit=np.any(motion[tri]>1e-8,axis=1);item={'N1':n,'purse':p,'broad':v,'plan_error_m':err,'moved_vertices':int(np.count_nonzero(motion>1e-8)),'max_move_m':float(motion.max()),'lip_geodesic_delta_max_m':float(d.max()),'stretch_by_role':{}}
            if hit.any():
                f=tri[hit];a=B[f][:,1:]-B[f][:,:1];b=Q[f][:,1:]-Q[f][:,:1];G0=a@np.transpose(a,(0,2,1));G1=b@np.transpose(b,(0,2,1));L=np.linalg.cholesky(G0);R=np.linalg.inv(L);S=np.sqrt(np.maximum(np.linalg.eigvalsh(R@G1@np.transpose(R,(0,2,1))),0));assert np.isfinite(S).all() and (S[:,0]>0).all()
                for i,label in enumerate(m2.SLOTS):
                    q=S[mat[hit]==i]
                    if len(q):item['stretch_by_role'][label]={'triangles':len(q),'principal_min':_quant(q[:,0]),'principal_max':_quant(q[:,1])}
            out.append(item)
    finally:
        nk.value=original[0];pk.value=original[1]
        if zk:zk.value=original[2]
        bpy.context.view_layer.update()
    return out

def apply_tissue(scene,prefix='D38',config=None,vertex_map=None,triangle_parent=None,implicit_identity=True,field_key=None,field_delta=None):
    assert prefix=='D38' and scene.name.startswith('24 |') and bool(field_key)==(field_delta is not None)
    source=next(s for s in bpy.data.scenes if s.name.startswith('22 |'));bpy.context.window.scene=source;bpy.context.view_layer.update();oldface=source.objects['D36 | '+m2.FACE];assert oldface.data.shape_keys.key_blocks[NKEY].value==1 and oldface.data.shape_keys.key_blocks[PKEY].value==0
    _,base=m2._coords(oldface);nd,pd=_key_world(oldface,NKEY),_key_world(oldface,PKEY)
    inside=set();full_eye={v.index for v in oldface.data.vertices if any(g.weight>0 for g in v.groups)}
    for side in ('R','L'):
        for g in ('rim','canthi','upper_ring1','upper_ring2','lower_ring1','lower_ring2','contact_ring2'):inside|=m2._group(oldface,f'E24 {side} | {g}')
    bpy.context.window.scene=scene;bpy.context.view_layer.update()
    oldctrl=bpy.data.node_groups['D36 | Makeup and tissue controls'];assert oldctrl.get('D33_surface_controls');selected={k:float(oldctrl.nodes[n].outputs[0].default_value) for k,n in m2.CONTROL_NAMES.items()};params=m2._params(selected|dict(config or {}));assert params==selected,'D38 must keep selected M2 values'
    pending=[];stats={}
    for role in m2.SKIN_ROLES:
        old=source.objects['D36 | '+role];o=scene.objects[prefix+' | '+role];face=role==m2.FACE;assert o.type=='MESH' and len(o.users_scene)==1 and o.users_scene[0]==scene and o.data.users==1 and o.data!=old.data
        expected=m2.SLOTS if face else ('skin',);assert len(o.material_slots)==len(expected) and all(q.link=='OBJECT' and q.material.name=='D36 | layered tissue | '+k for q,k in zip(o.material_slots,expected));assert all(o.data.attributes.get(prefix+'_'+k) is None for k in FIELDS)
        n,N=len(old.data.vertices),len(o.data.vertices);rows=_mapping(n,N,vertex_map if face else None,implicit_identity if face else True)
        if not face:assert n==N and len(old.data.polygons)==len(o.data.polygons)
        errors={p+'_'+k:_field_check(_read(old,p,k),_read(o,p,k),rows) for p in OLD for k in FIELDS}
        ca,cb=_color(old),_color(o);assert (ca is None)==(cb is None) and (ca is not None or not face);ce=0. if ca is None else _field_check(ca,cb,rows,tol=.009)
        _field_check(np.asarray([v.co[:] for v in old.data.vertices],dtype=np.float32),np.asarray([v.co[:] for v in o.data.vertices],dtype=np.float32),rows)
        fs={k:_read(o,'D36',k).copy() for k in FIELDS};rec={'native_pts':N,'mapped_nonidentity':N-len(_identity(rows)),'max_inherited_field_error':max(errors.values()),'legacy_color_linear_quantization_max':ce,'new_attrs':[prefix+'_'+k for k in FIELDS]}
        if face:
            oldkeys=old.data.shape_keys.key_blocks;newkeys=o.data.shape_keys.key_blocks;assert set(newkeys.keys())==set(oldkeys.keys())|({field_key} if field_key else set())
            for k in oldkeys:
                q=newkeys[k.name];assert q.value==k.value and q.relative_key.name==k.relative_key.name
                _field_check(np.asarray([v.co[:] for v in k.data],dtype=np.float32),np.asarray([v.co[:] for v in q.data],dtype=np.float32),rows)
            par=np.asarray(triangle_parent if triangle_parent is not None else list(range(len(old.data.polygons))),dtype=np.int64);assert len(par)==len(o.data.polygons) and np.all((par>=0)&(par<len(old.data.polygons)))
            for i,p in enumerate(o.data.polygons):
                src=old.data.polygons[int(par[i])];assert p.material_index==src.material_index,(i,'FACE role drift');assert all(set(rows[j][0])<=set(src.vertices[:]) for j in p.vertices),(i,'nonconforming parent map')
            assert not old.data.uv_layers and not o.data.uv_layers
            r=_region(o);edge=sorted(r[0]&r[1]);skinonly=sorted(set(range(N))-(r[1]|r[2]));assert edge and np.all(fs['LipD'][edge]==0.) and np.all(fs['LipD'][skinonly]==0.)
            pure=np.asarray([i for i,(j,w) in enumerate(rows) if set(j)<=inside],dtype=np.int64);prot=np.asarray([i for i,(j,w) in enumerate(rows) if set(j)<=full_eye],dtype=np.int64);mixed=[i for i,(j,w) in enumerate(rows) if set(j)&inside and not set(j)<=inside];assert len(pure)>=len(inside) and len(prot)>=len(full_eye) and np.all(fs['LinerD'][pure]>=.025-1e-8) and np.all(fs['LinerT'][pure]==0.)
            rec.update(boundary_count=len(edge),pure_E24_liner=len(pure),pure_E24_geometry=len(prot),mixed_E24_parent_count=len(mixed),min_protected_liner=float(fs['LinerD'][pure].min()));face_rows=rows;face_protected=prot
        else:
            assert list(old.data.uv_layers.keys())==list(o.data.uv_layers.keys())
            for u in old.data.uv_layers:assert np.array_equal(np.asarray([x.uv[:] for x in u.data]),np.asarray([x.uv[:] for x in o.data.uv_layers[u.name].data]))
            assert tuple(tuple(p.vertices) for p in old.data.polygons)==tuple(tuple(p.vertices) for p in o.data.polygons)
        stats[role]=rec;pending.append((role,o,expected,fs,_fp(o)))
    f,fs=pending[0][1],pending[0][3];g,gs=pending[1][1],pending[1][3];F=m2._coords(f)[0];G=m2._coords(g)[0];kd=KDTree(len(G))
    for j,c in enumerate(G):kd.insert(c,j)
    kd.balance();pairs=[]
    for i,c in enumerate(F):
        _,j,d=kd.find(c)
        if d<=1e-6:pairs.append((i,j))
    assert len(pairs)>=36 and max(float(np.linalg.norm(fs['SkinRest'][i]-gs['SkinRest'][j])) for i,j in pairs)<=1e-7
    assert not any(bpy.data.node_groups.get(prefix+' | '+n) for n in ('Layered living tissue','Makeup and tissue controls'));assert not any(bpy.data.materials.get(prefix+' | layered tissue | '+k) for k in m2.SLOTS)
    ctrl=m2._controls(prefix,params);tree=m2._tissue(prefix,ctrl);mats={k:m2._material(prefix,tree,k) for k in m2.SLOTS}
    for role,o,expected,fs,fp in pending:
        m2._write_fields(o,prefix,fs)
        for i,k in enumerate(expected):o.material_slots[i].material=mats[k]
        bpy.context.view_layer.update();assert _fp(o)==fp and all(np.array_equal(_read(o,prefix,k),v) for k,v in fs.items()),(role,'Surface mutation')
    poses=_pose_guard(pending[0][1],base,nd,pd,face_rows,pending[0][3],face_protected,field_key,field_delta);assert _fp(pending[0][1])==pending[0][4]
    assert selected=={k:float(oldctrl.nodes[n].outputs[0].default_value) for k,n in m2.CONTROL_NAMES.items()}
    return {'variant':'M2-equivalent mapped D36','remeasure_lip':False,'controls':params,'control_group':ctrl.name,'tissue_group':tree.name,'roles':stats,'coincident_seam_vertices':len(pairs),'poses':poses}

def set_makeup(prefix,value):m2.set_makeup(prefix,value)
def set_control(prefix,key,value):m2.set_control(prefix,key,value)
