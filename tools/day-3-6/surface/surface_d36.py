import bpy,sys,numpy as np
from pathlib import Path
from mathutils.kdtree import KDTree
for parent in Path(__file__).resolve().parents:
    for p in (parent/'day-3-5/surface',parent/'repo/tools/day-3-5/surface'):
        if (p/'surface_d35.py').is_file():sys.path.insert(0,str(p));break
    else:continue
    break
from surface_d35 import _read,_finger,_h,m2,FIELDS

def _mapping(n,N,vertex_map,implicit_identity):
    vm={int(i):p for i,p in dict(vertex_map or {}).items()};assert all(0<=i<N for i in vm)
    rows=[]
    for i in range(N):
        p=vm.get(i)
        if p is None:
            assert implicit_identity and i<n,('Missing target vertex map',i);p=[(i,1.)]
        j=np.asarray([int(k) for k,w in p],dtype=np.int64);w=np.asarray([float(w) for k,w in p],dtype=np.float64)
        assert len(j)>0 and len(set(j))==len(j) and np.all((j>=0)&(j<n)) and np.isfinite(w).all() and np.all(w>=0) and abs(float(w.sum())-1.)<1e-8
        rows.append((j,w))
    return rows

def _transfer(a,rows):return np.asarray([np.tensordot(w,a[j].astype(np.float64),axes=1) for j,w in rows]).astype(a.dtype)
def _identity(rows):return [(i,int(j[0])) for i,(j,w) in enumerate(rows) if len(j)==1 and w[0]==1.]
def _field_check(a,b,rows,tol=2e-8):
    expected=_transfer(a,rows);err=float(np.max(np.abs(b.astype(float)-expected.astype(float))))
    for i,j in _identity(rows):assert np.array_equal(b[i],a[j]),('Identity field changed',i,j)
    assert err<=tol,('Mapped field error',err,tol);return err

def _read_mesh(m,p,k):
    a=m.attributes[p+'_'+k];v=k=='SkinRest';assert a.domain=='POINT' and a.data_type==('FLOAT_VECTOR' if v else 'FLOAT')
    z=np.empty(len(a.data)*(3 if v else 1),dtype=np.float32);a.data.foreach_get('vector' if v else 'value',z)
    return z.reshape(-1,3) if v else z

def _color(o):
    a=o.data.color_attributes.get('Color')
    if a is None:return None
    assert a.domain=='POINT' and a.data_type=='BYTE_COLOR';return np.asarray([x.color[:] for x in a.data],dtype=np.float32)

def _region(o):return [{i for p in o.data.polygons if p.material_index==k for i in p.vertices} for k in range(3)]
def _quant(x):return {str(p):float(np.percentile(x,p)) for p in (0,5,50,95,100)}

def _pose_guard(o,oldE,rows,pose_key,attrs,protected,strict_neutral=True,neutral_delta=None):
    k=o.data.shape_keys.key_blocks.get(pose_key) if pose_key else None
    if pose_key:assert k is not None,pose_key
    initial=k.value if k else None;poses=[0.,.5,1.] if k else [None];target=_transfer(oldE,rows);out=[];neutral=None
    base_target=target.copy()
    if neutral_delta is not None:
        d=np.asarray(neutral_delta,dtype=np.float64)
        assert d.shape==target.shape and np.isfinite(d).all() and np.all(d[protected]==0.),'Invalid explicit neutral plan'
        target=base_target+d
    assert strict_neutral or neutral_delta is not None,'No unverified relaxed neutral'
    tri=np.asarray([p.vertices[:] for p in o.data.polygons],dtype=np.int64);assert tri.shape[1]==3
    mat=np.asarray([p.material_index for p in o.data.polygons]);r=_region(o);edge=sorted(r[0]&r[1]);skinonly=sorted(set(range(len(rows)))-(r[1]|r[2]));assert edge
    try:
        for val in poses:
            if k:k.value=val
            bpy.context.view_layer.update();V,E=m2._coords(o)
            if neutral is None:
                neutral=E.copy();nerr=float(np.max(np.linalg.norm(E-target,axis=1)))
                assert nerr<=2e-7,('Neutral map/explicit planned geometry mismatch',nerr)
            assert np.max(np.linalg.norm(E[protected]-target[protected],axis=1))<=2e-7,'E24 protected geometry moves'
            ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get());M=ev.to_mesh()
            try:
                for name,ar in attrs.items():assert np.array_equal(_read_mesh(M,'D34',name),ar) and np.array_equal(_read_mesh(M,'D36',name),ar),(name,val,'evaluated field drift')
            finally:ev.to_mesh_clear()
            gd=m2._distance(m2._edges(o.data,E),{i:0. for i in edge},restrict=r[1]|r[2],limit=.020);gd[skinonly]=0.
            d=np.abs(gd.astype(np.float32)-attrs['LipD']);move=np.linalg.norm(E-neutral,axis=1);hit=np.any(move[tri]>1e-8,axis=1)
            item={'key_value':val,'neutral_map_max_m':nerr,'moved_vertices':int(np.count_nonzero(move>1e-8)),'max_move_m':float(move.max()),'lip_geodesic_delta_max_m':float(d.max()),'lip_geodesic_delta_count_gt20nm':int(np.count_nonzero(d>2e-8)),'stretch_by_role':{}}
            if hit.any():
                t=tri[hit];a=neutral[t][:,1:]-neutral[t][:,:1];b=E[t][:,1:]-E[t][:,:1];G0=a@np.transpose(a,(0,2,1));G1=b@np.transpose(b,(0,2,1));L=np.linalg.cholesky(G0);Q=np.linalg.inv(L);S=np.sqrt(np.maximum(np.linalg.eigvalsh(Q@G1@np.transpose(Q,(0,2,1))),0));assert np.isfinite(S).all() and (S[:,0]>0).all()
                for idx,label in enumerate(m2.SLOTS):
                    R=S[mat[hit]==idx]
                    if len(R):item['stretch_by_role'][label]={'triangles':len(R),'principal_min':_quant(R[:,0]),'principal_max':_quant(R[:,1])}
            out.append(item)
    finally:
        if k:k.value=initial
        bpy.context.view_layer.update()
    return out

def apply_tissue(scene,prefix='D36',config=None,vertex_map=None,triangle_parent=None,implicit_identity=True,pose_key=None,strict_neutral=True,neutral_delta=None):
    assert prefix=='D36' and scene.name.startswith('22 |')
    oldscene=next(s for s in bpy.data.scenes if s.name.startswith('20 |'))
    bpy.context.window.scene=oldscene;bpy.context.view_layer.update();oldface=oldscene.objects['D34 | '+m2.FACE];_,oldE=m2._coords(oldface)
    inside=set()
    for side in ('R','L'):
        for g in ('rim','canthi','upper_ring1','upper_ring2','lower_ring1','lower_ring2','contact_ring2'):inside|=m2._group(oldface,f'E24 {side} | {g}')
    bpy.context.window.scene=scene;bpy.context.view_layer.update()
    oldctrl=bpy.data.node_groups['D34 | Makeup and tissue controls'];assert oldctrl.get('D33_surface_controls');selected={k:float(oldctrl.nodes[n].outputs[0].default_value) for k,n in m2.CONTROL_NAMES.items()};params=m2._params(selected|dict(config or {}))
    pending=[];stats={}
    for role in m2.SKIN_ROLES:
        old=oldscene.objects['D34 | '+role];o=scene.objects[prefix+' | '+role];face=role==m2.FACE
        assert o.type=='MESH' and len(o.users_scene)==1 and o.users_scene[0]==scene and o.data.users==1 and o.data!=old.data
        expected=m2.SLOTS if face else ('skin',);assert len(o.material_slots)==len(expected) and all(q.link=='OBJECT' and q.material.name=='D34 | layered tissue | '+k for q,k in zip(o.material_slots,expected));assert all(o.data.attributes.get(prefix+'_'+k) is None for k in FIELDS)
        n,N=len(old.data.vertices),len(o.data.vertices);rows=_mapping(n,N,vertex_map if face else None,implicit_identity if face else True)
        if not face:assert n==N and len(old.data.polygons)==len(o.data.polygons)
        errors={p+'_'+k:_field_check(_read(old,p,k),_read(o,p,k),rows) for p in ('D33','D34') for k in FIELDS}
        ca,cb=_color(old),_color(o);assert (ca is None)==(cb is None) and (ca is not None or not face);ce=0. if ca is None else _field_check(ca,cb,rows,tol=.009)
        fs={k:_read(o,'D34',k).copy() for k in FIELDS};rec={'native_pts':N,'mapped_nonidentity':N-len(_identity(rows)),'max_point_field_error':max(errors.values()),'legacy_color_linear_quantization_max':ce,'new_attrs':[prefix+'_'+k for k in FIELDS]}
        if face:
            P=np.asarray(triangle_parent if triangle_parent is not None else list(range(len(old.data.polygons))),dtype=np.int64)
            assert len(P)==len(o.data.polygons) and np.all((P>=0)&(P<len(old.data.polygons)))
            for i,p in enumerate(o.data.polygons):
                src=old.data.polygons[int(P[i])];assert p.material_index==src.material_index,(i,'FACE role drift')
                assert all(set(rows[j][0])<=set(src.vertices[:]) for j in p.vertices),(i,'nonconforming face parent map')
            assert not old.data.uv_layers and not o.data.uv_layers, 'Unexpected new face UV contract'
            r=_region(o);edge=sorted(r[0]&r[1]);skinonly=sorted(set(range(N))-(r[1]|r[2]));assert edge and np.all(fs['LipD'][edge]==0.) and np.all(fs['LipD'][skinonly]==0.) and np.all((fs['LipD']>=0.)&(fs['LipD']<=.02000001))
            protected=np.asarray([i for i,(j,w) in enumerate(rows) if set(j)<=inside],dtype=np.int64);mixed=[i for i,(j,w) in enumerate(rows) if set(j)&inside and not set(j)<=inside];assert len(protected)>=len(inside) and np.all(fs['LinerD'][protected]>=.025-1e-8) and np.all(fs['LinerT'][protected]==0.)
            rec.update(boundary_count=len(edge),pure_E24_protected=len(protected),mixed_E24_parent_count=len(mixed),min_protected_liner=float(fs['LinerD'][protected].min()))
            face_rows=rows;face_protected=protected
        else:
            assert np.array_equal(np.asarray([v.co[:] for v in old.data.vertices]),np.asarray([v.co[:] for v in o.data.vertices]))
            assert list(old.data.uv_layers.keys())==list(o.data.uv_layers.keys())
            for u in old.data.uv_layers:assert np.array_equal(np.asarray([x.uv[:] for x in u.data]),np.asarray([x.uv[:] for x in o.data.uv_layers[u.name].data]))
            assert tuple(tuple(p.vertices) for p in old.data.polygons)==tuple(tuple(p.vertices) for p in o.data.polygons)
        stats[role]=rec;pending.append((role,o,expected,fs,_finger(o)))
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
        bpy.context.view_layer.update();assert _finger(o)==fp and all(np.array_equal(_read(o,prefix,k),v) for k,v in fs.items()),(role,'Surface mutation')
    poses=_pose_guard(pending[0][1],oldE,face_rows,pose_key,pending[0][3],face_protected,strict_neutral,neutral_delta)
    assert _finger(pending[0][1])==pending[0][4], 'Pose guard failed to restore geometry'
    assert selected=={k:float(oldctrl.nodes[n].outputs[0].default_value) for k,n in m2.CONTROL_NAMES.items()}
    return {'variant':'M2-equivalent mapped D34','remeasure_lip':False,'controls':params,'control_group':ctrl.name,'tissue_group':tree.name,'roles':stats,'coincident_seam_vertices':len(pairs),'poses':poses}

def set_makeup(prefix,value):m2.set_makeup(prefix,value)
def set_control(prefix,key,value):m2.set_control(prefix,key,value)
