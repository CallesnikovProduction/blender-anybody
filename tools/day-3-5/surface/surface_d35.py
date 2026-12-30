import bpy, hashlib, sys
import numpy as np
from pathlib import Path
from mathutils.kdtree import KDTree
for parent in Path(__file__).resolve().parents:
    for p in (parent/'day-3-3/surface',parent/'repo/tools/day-3-3/surface'):
        if (p/'surface_d33_m2.py').is_file():sys.path.insert(0,str(p));break
    else:continue
    break
import surface_d33_m2 as m2
FIELDS=('SkinRest','LipD','UpperD','LowerD','LinerD','LinerT')
def _read(o,prefix,k):
    n=len(o.data.vertices);a=o.data.attributes[prefix+'_'+k];v=k=='SkinRest'
    assert a.domain=='POINT' and a.data_type==('FLOAT_VECTOR' if v else 'FLOAT') and len(a.data)==n
    z=np.empty(n*(3 if v else 1),dtype=np.float32);a.data.foreach_get('vector' if v else 'value',z)
    z=z.reshape(n,3) if v else z
    assert np.isfinite(z).all();return z

def _h(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def _finger(o):
    m=o.data;V,E=m2._coords(o)
    return (m2._finger_mesh(m),_h(V),_h(E),tuple(tuple(p.vertices) for p in m.polygons),_h(np.asarray([x.vector[:] for x in m.corner_normals],dtype=np.float32)),tuple((u.name,_h(np.asarray([x.uv[:] for x in u.data],dtype=np.float32))) for u in m.uv_layers),tuple((k.name,k.value,k.relative_key.name,_h(np.asarray([v.co[:] for v in k.data],dtype=np.float32))) for k in m.shape_keys.key_blocks) if m.shape_keys else (),tuple((p,k,_h(_read(o,p,k))) for p in ('D33','D34') for k in FIELDS))

def _mapped(old,new,vm):
    n=len(old);N=len(new)
    assert N>=n and set(vm)==set(range(n,N)), 'Append-only map must cover exactly all new vertices'
    assert np.array_equal(old,new[:n]), 'Any inherited survivor field changed'
    for i,parents in vm.items():
        ids=np.asarray([int(j) for j,w in parents],dtype=np.int64);w=np.asarray([float(w) for j,w in parents],dtype=np.float64)
        assert len(ids)>0 and len(set(ids))==len(ids) and np.all((ids>=0)&(ids<n)) and np.isfinite(w).all() and np.all(w>=0) and abs(float(w.sum())-1.)<1e-8
        expect=np.tensordot(w,old[ids].astype(np.float64),axes=1).astype(np.float32)
        assert np.allclose(new[i],expect,rtol=0,atol=2e-8), ('Inherited interpolated field mismatch',i)

def apply_tissue(scene,prefix='D35',config=None,vertex_map=None,affected=(),remeasure_lip=False):
    assert prefix=='D35' and scene.name.startswith('21 |')
    src=next(s for s in bpy.data.scenes if s.name.startswith('20 |'))
    bpy.context.window.scene=scene;bpy.context.view_layer.update()
    vm={int(i):p for i,p in dict(vertex_map or {}).items()};affected=set(map(int,affected));assert set(vm)<=affected
    oldctrl=bpy.data.node_groups['D34 | Makeup and tissue controls'];assert oldctrl.get('D33_surface_controls')
    selected={k:float(oldctrl.nodes[n].outputs[0].default_value) for k,n in m2.CONTROL_NAMES.items()};params=m2._params(selected|dict(config or {}))
    pending=[];role_stats={}
    for role in m2.SKIN_ROLES:
        old=src.objects['D34 | '+role];o=scene.objects[prefix+' | '+role];face=role==m2.FACE
        assert o.type=='MESH' and len(o.users_scene)==1 and o.users_scene[0]==scene and o.data.users==1 and o.data!=old.data
        expected=m2.SLOTS if face else ('skin',)
        assert len(o.material_slots)==len(expected) and all(q.link=='OBJECT' and q.material.name=='D34 | layered tissue | '+k for q,k in zip(o.material_slots,expected))
        assert all(o.data.attributes.get(prefix+'_'+k) is None for k in FIELDS)
        localmap=vm if face else {};localaffected=affected if face else set();N=len(o.data.vertices);n=len(old.data.vertices)
        assert all(0<=i<N for i in localaffected)
        held=np.asarray(sorted(set(range(n))-localaffected),dtype=np.int64)
        a=np.asarray([v.co[:] for v in old.data.vertices],dtype=np.float32);b=np.asarray([v.co[:] for v in o.data.vertices],dtype=np.float32)
        assert np.array_equal(a[held],b[held]),(role,'survivor coordinates outside authorized region')
        for p in ('D33','D34'):
            for k in FIELDS:_mapped(_read(old,p,k),_read(o,p,k),localmap)
        fs={k:_read(o,'D34',k).copy() for k in FIELDS};native,stats=m2._fields(o,prefix,face)
        max_geo_delta=0.;num_geo_delta=0;outside_geo_delta=0
        if face:
            r=[{i for p in o.data.polygons if p.material_index==k for i in p.vertices} for k in range(3)]
            assert set(p.material_index for p in o.data.polygons)=={0,1,2}
            edge=sorted(r[0]&r[1]);skin_only=sorted(set(range(N))-(r[1]|r[2]));assert edge
            geo=np.asarray(native['LipD'],dtype=np.float32);delta=np.abs(geo-fs['LipD']);outside=np.asarray(sorted(set(range(N))-localaffected),dtype=np.int64)
            max_geo_delta=float(delta.max());num_geo_delta=int(np.count_nonzero(delta>2e-8));outside_geo_delta=int(np.count_nonzero(delta[outside]>2e-8))
            if remeasure_lip:
                assert np.array_equal(geo[outside],fs['LipD'][outside]), 'Geodesic change outside authorized patch; refuse'
                ix=np.asarray(sorted(localaffected),dtype=np.int64);fs['LipD'][ix]=geo[ix]
            assert np.all(fs['LipD'][edge]==0.) and np.all(fs['LipD'][skin_only]==0.) and np.all((fs['LipD']>=0.)&(fs['LipD']<=.02000001)), 'Mapped material distance leaked or missed native lip boundary'
            for k in ('UpperD','LowerD','LinerD','LinerT'):
                assert np.allclose(np.asarray(native[k],dtype=np.float32)[outside],fs[k][outside],rtol=0,atol=2e-8),(k,'unexplained ocular field change')
            inside=set()
            for side in ('R','L'):
                for g in ('rim','canthi','upper_ring1','upper_ring2','lower_ring1','lower_ring2','contact_ring2'):
                    inside|=m2._group(o,f'E24 {side} | {g}')
            ii=sorted(inside);assert inside.isdisjoint(localaffected) and np.all(fs['LinerD'][ii]>=.025-1e-8) and np.all(fs['LinerT'][ii]==0.)
            stats['protected_contact_count']=len(ii);stats['min_contact_liner_m']=float(fs['LinerD'][ii].min())
        role_stats[role]={'new_attributes':[prefix+'_'+k for k in FIELDS],'mapped_new_vertices':len(localmap),'geodesic_max_delta_m':max_geo_delta,'geodesic_delta_count_gt20nm':num_geo_delta,'outside_geodesic_delta_count_gt20nm':outside_geo_delta,'native_mask_stats':stats,'field_sha':{k:_h(v) for k,v in fs.items()}}
        pending.append((role,o,expected,fs,_finger(o)))
    # True coincident skin/support seam shares unchanged body rest, not fresh projected coordinates.
    f,fs=pending[0][1],pending[0][3];g,gs=pending[1][1],pending[1][3]
    F=np.asarray(m2._coords(f)[0]);G=np.asarray(m2._coords(g)[0]);kd=KDTree(len(G))
    for j,c in enumerate(G):kd.insert(c,j)
    kd.balance();pairs=[]
    for i,c in enumerate(F):
        _,j,d=kd.find(c)
        if d<=1e-6:pairs.append((i,j))
    assert len(pairs)==36 and max(float(np.linalg.norm(fs['SkinRest'][i]-gs['SkinRest'][j])) for i,j in pairs)<=1e-7
    assert not any(bpy.data.node_groups.get(prefix+' | '+n) for n in ('Layered living tissue','Makeup and tissue controls'))
    assert not any(bpy.data.materials.get(prefix+' | layered tissue | '+k) for k in m2.SLOTS)
    ctrl=m2._controls(prefix,params);tree=m2._tissue(prefix,ctrl);mats={k:m2._material(prefix,tree,k) for k in m2.SLOTS}
    for role,o,expected,fs,fp in pending:
        m2._write_fields(o,prefix,fs)
        for i,k in enumerate(expected):o.material_slots[i].material=mats[k]
        bpy.context.view_layer.update()
        assert _finger(o)==fp,(role,'Surface touched geometry or inherited fields')
        assert all(np.array_equal(_read(o,prefix,k),v) for k,v in fs.items())
    assert selected=={k:float(oldctrl.nodes[n].outputs[0].default_value) for k,n in m2.CONTROL_NAMES.items()}
    return {'variant':'M2-equivalent','remeasure_lip':bool(remeasure_lip),'controls':params,'control_group':ctrl.name,'tissue_group':tree.name,'roles':role_stats,'coincident_seam_vertices':len(pairs)}

def set_makeup(prefix,value):m2.set_makeup(prefix,value)
def set_control(prefix,key,value):m2.set_control(prefix,key,value)
