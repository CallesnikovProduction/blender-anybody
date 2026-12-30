"""Compose three bounded components in an isolated scene, never edit the archive."""
import bpy,sys,numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for role in ('anatomy','surface','groom'):sys.path.insert(0,str(ROOT/role))
from surface_d39 import apply_surface
from lid_geometry import apply_lid,KEY,NKEY,PKEY,native,tree,geometry,nonincident,FACE
from d39_brow_infill import apply_brows
from d39_lash_transport import apply_lashes

def bake_supported_lid(scene,prefix,report):
    """Freeze the checked lid and native attached lashes as a static rest study.
    Old key names/relative offsets are retained; rollback is the exact S22 scene.
    """
    bpy.context.window.scene=scene;bpy.context.view_layer.update()
    o=scene.objects[prefix+' | '+FACE];K=o.data.shape_keys.key_blocks;k=K[KEY]
    assert k.value==1 and K[NKEY].value==1 and K[PKEY].value==0
    before={n:np.array([tuple(v.co)for v in q.data],dtype=np.float64) for n,q in [(x.name,x)for x in K if x.name!=KEY]}
    raw_before=np.array([tuple(v.co)for v in o.data.vertices],dtype=np.float64)
    relatives={q.name:q.relative_key.name for q in K if q.name!=KEY}
    values={q.name:q.value for q in K if q.name!=KEY}
    D=np.array([tuple(v.co)for v in k.data],dtype=np.float64)-before[k.relative_key.name]
    affected=np.linalg.norm(D,axis=1)>0
    refs={}
    for x in scene.objects:
        if x.type=='MESH' and x!=o:
            p,t,m=native(x);refs[x.name]=tree(p,t)
    def snap():
        P,T,M=native(o);X=tree(P,T);return P,T,M,{name:set(X.overlap(obj))for name,obj in refs.items()},nonincident(X,T)
    states={}
    for n,p in ((1.,0.),(1.,.5),(1.,1.),(0.,0.),(.5,0.),(0.,1.)):
        K[NKEY].value=n;K[PKEY].value=p;bpy.context.view_layer.update();states[n,p]=snap()
    K[NKEY].value=1.;K[PKEY].value=0.;k.value=0.;o.shape_key_remove(k)
    K=o.data.shape_keys.key_blocks
    for name,q in [(x.name,x)for x in K]:q.data.foreach_set('co',(before[name]+D).astype(np.float32).ravel())
    # Preserve the independent raw/basis offset, rather than replacing it with Basis.
    o.data.vertices.foreach_set('co',(raw_before+D).astype(np.float32).ravel())
    o.data.update();bpy.context.view_layer.update()
    relative_errors={name:float(np.max(np.linalg.norm((np.array([tuple(v.co)for v in K[name].data])-np.array([tuple(v.co)for v in K[relatives[name]].data]))-(before[name]-before[relatives[name]]),axis=1))) for name in before}
    raw_new=np.array([tuple(v.co)for v in o.data.vertices]);assert np.array_equal(raw_new[~affected],raw_before[~affected]) and np.max(np.linalg.norm(raw_new-(raw_before+D),axis=1))<1e-7
    assert max(relative_errors.values())<1e-7 and set(K.keys())==set(before) and all(K[n].relative_key.name==relatives[n] for n in before)
    # Strictly preserve the validated selected-state contact pairs and actual pose replay.
    errors=[]
    for (n,p),(P,T,M,contacts,selfhit) in states.items():
        K[NKEY].value=n;K[PKEY].value=p;bpy.context.view_layer.update();Q,U,V,newpairs,news=snap()
        err=float(np.max(np.linalg.norm(Q-P,axis=1)));assert err<1e-7 and np.array_equal(U,T) and np.array_equal(V,M) and np.array_equal(Q[~affected],P[~affected])
        assert newpairs==contacts and news==selfhit,('static bake contact drift',n,p,[(name,len(newpairs[name]-v),len(v-newpairs[name]))for name,v in contacts.items()if newpairs[name]!=v])
        errors.append(err)
    for n,v in values.items():K[n].value=v
    bpy.context.view_layer.update()
    return {'static_baked':True,'affected_vertices':int(affected.sum()),'prior_keys_preserved':list(before),'relative_delta_error_m':relative_errors,'selected_state_replay_max_m':max(errors),'pose_state_count':len(errors),'old_S22_exact_rollback':True}
def apply_all(scene,prefix,surface,lid,brow,with_eye=True):
    result={'surface':apply_surface(scene,prefix,config=surface)}
    if with_eye:
        result['anatomy']=apply_lid(scene,prefix,c=lid)
        result['static_bake']=bake_supported_lid(scene,prefix,result['anatomy'])
        result['lashes']=apply_lashes(scene,prefix)
        if result['lashes']['decision']!='PASS':raise RuntimeError('Lash transport HOLD: '+str(result['lashes']))
    result['brows']=apply_brows(scene,prefix,config=brow)
    assert result['brows']['decision']=='GENERATION_TECH_PASS'
    return result

def apply_geometry_stage(scene,prefix,surface,lid):
    """Diagnostic native carrier only. Never deliver or promote pre-groom geometry."""
    result={'surface':apply_surface(scene,prefix,config=surface)}
    result['anatomy']=apply_lid(scene,prefix,c=lid)
    result['static_bake']=bake_supported_lid(scene,prefix,result['anatomy'])
    scene['scope']='DIAGNOSTIC ONLY: upper lid carrier; dependent lashes not yet transported.'
    return result
