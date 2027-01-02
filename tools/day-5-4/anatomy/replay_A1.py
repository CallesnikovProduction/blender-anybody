"""Pure certified A1 replay for edition integration. Requires the complete
actual isolated 198-state certificate, exact source native face data and current
actual attached groom. Does not regenerate or tune a geometry field."""
import sys,json
from pathlib import Path
import bpy,numpy as np
from apply_static import actual_capsule_aabbs,sha
from static_purse import combined_aabb_clear
from perioral_reconstruction import F

def replay_under_eye(scene,prefix,config):
    c=config
    assert sha(c['certificate_path'])==c['certificate_sha256'] and sha(c['native_path'])==c['native_sha256'] and sha(c['field_path'])==c['field_sha256']
    cert=json.load(open(c['certificate_path']));assert cert['decision']=='PASS' and cert['mode']=='A1' and cert['actual_evaluations']==198 and cert['actual_nonzero_evaluations']==132 and cert['old_neutral_exact'] and cert['old_keys_raw_groups_attrs_exact'] and cert['new_key']==c['new_key'] and cert['default']==0.
    sys.path.insert(0,str(Path(c['helper_path']).resolve()));sys.path.insert(0,str(Path(c['relief_path']).resolve()));import refine_native as R;from relief_refine import basal;from apply_relief import payload,same
    a=np.load(c['native_path']);f=np.load(c['field_path']);D=f['delta'];L=f['locked'];affected=f['affected_parents'];assert np.isfinite(D).all() and not np.any(D[L])
    bpy.context.window.scene=scene;bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study'];bpy.context.view_layer.update();o=scene.objects[prefix+' | '+F]
    assert set(o.users_scene)=={scene} and o.data.users==1 and not o.modifiers and not o.data.has_custom_normals and np.array_equal(np.asarray(o.matrix_world),np.eye(4))
    P,T,M,N=R.native(o,True);assert all(np.array_equal(x,y)for x,y in zip((P,T,M,N),(a[F+'__P'],a[F+'__T'],a[F+'__M'],a[F+'__N'])))
    K=o.data.shape_keys.key_blocks;assert o.data.shape_keys.use_relative and not o.data.shape_keys.animation_data and c['new_key']not in K
    assert list(K.keys())==a[F+'__key_names'].tolist() and np.array_equal(np.array([k.value for k in K]),a[F+'__key_values'])
    coords=np.array([np.asarray([tuple(v.co)for v in k.data])for k in K]);assert np.array_equal(coords,a[F+'__keys'])
    raw=np.array([tuple(v.co)for v in o.data.vertices]);assert np.array_equal(raw,a[F+'__raw'])
    prior_values=[float(k.value)for k in K];prior_meta={k.name:(k.relative_key.name,k.slider_min,k.slider_max,k.interpolation,k.vertex_group,k.mute)for k in K};pay=payload(o,R);active=o.active_shape_key_index
    # Exact native source point/corner attributes and vertex weights.
    for attr in o.data.attributes:
        n=F+'__attr__'+attr.name
        if n in a.files and attr.name!='position' and attr.data_type in ('FLOAT','FLOAT_VECTOR','FLOAT2','INT','BOOLEAN','FLOAT_COLOR','BYTE_COLOR'):
            assert np.array_equal(R.attrvals(attr)[1],a[n]),('source attribute mismatch',attr.name)
    for g in o.vertex_groups:
        w=np.zeros(len(P))
        for v in o.data.vertices:
            for j in v.groups:
                if j.group==g.index:w[v.index]=j.weight
        assert np.array_equal(w,a[F+'__group__'+g.name]),('source group',g.name)
    for ob in scene.objects:
        if ob.type=='CURVES':
            ti=np.array([v.value for v in ob.data.attributes['d33_attach_triangle'].data]);assert not np.any(D[T[ti]])
    # Current actual B3 (if present) and all other native curves are read
    # directly, using conservative full sweep over certified old poses.
    Ps=[a[F+'__state_'+str(i)+'__P']*1000. for i in range(33)]
    # Inflate curve AABBs by the strict source certificate replay tolerance
    # to account for native float serialization in the reconstructed key.
    lo,hi=actual_capsule_aabbs(scene,prefix);tol=c['replay_tol_m']*1000.;block,seg=combined_aabb_clear(Ps,T,affected,D*1000.,lo-tol,hi+tol);assert not block,('current combined groom possible contact',block[:12])
    others={ob.name:R.native(ob,True)for ob in scene.objects if ob.type=='MESH'and ob!=o};refs={n:R.tree(q)for n,q in others.items()};A=R.tree((P,T,M,N));ss0=R.nonincident(A,T);cc0={n:set(A.overlap(q))for n,q in refs.items()};w0=R.witnesses({F:(P,T,M,N)},{F:A},c);b0=basal(R,A,M,c)
    k=o.shape_key_add(name=c['new_key'],from_mix=False);k.relative_key=K['Basis'];k.slider_min=0.;k.slider_max=1.;k.data.foreach_set('co',(coords[0]+D).astype(np.float32).ravel())
    for val in (0.,1.,0.):
        k.value=val;bpy.context.view_layer.update();Q=R.native(o,True);err=np.linalg.norm(Q[0]-P-D*val,axis=1).max();assert err<c['replay_tol_m'] and np.array_equal(Q[1],T) and np.array_equal(Q[2],M) and np.array_equal(Q[0][L],P[L])
        if val==0:assert np.array_equal(Q[0],P) and np.array_equal(Q[3],N)
        X=R.tree(Q);assert R.nonincident(X,T)==ss0 and {n:set(X.overlap(q))for n,q in refs.items()}==cc0
        R.witness_equal(w0,R.witnesses({F:Q},{F:X},c),np.arange(len(T)),c['witness_tol_m']);R.witness_equal(b0,basal(R,X,M,c),np.arange(len(T)),c['witness_tol_m'])
    o.active_shape_key_index=active;same(pay,payload(o,R));assert np.array_equal(np.array([tuple(v.co)for v in o.data.vertices]),raw)
    for i,n in enumerate(a[F+'__key_names']):
        j=K[str(n)];assert np.array_equal(np.array([tuple(v.co)for v in j.data]),coords[i]) and j.value==prior_values[i] and (j.relative_key.name,j.slider_min,j.slider_max,j.interpolation,j.vertex_group,j.mute)==prior_meta[str(n)]
    assert all(all(np.array_equal(x,y)for x,y in zip(v,R.native(scene.objects[n],True)))for n,v in others.items())
    return {'decision':'PASS','new_key':k.name,'default':0.,'source_certificate':c['certificate_sha256'],'source_native_face_and_old_keys_exact':True,'current_groom_capsule_swept_aabb_disjoint':True,'current_groom_candidates':seg,'actual_neutral_selected_rollback_P_N_and_contacts':True,'scope':'Exact certified field replay; 198-state certificate was independently performed on identical source face/key arrays, not repeated in this replay.'}
