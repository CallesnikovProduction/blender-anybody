"""Apply one selected native cheek/alar geometric relief with exact rollback,
historical native state/contact and old attribute preservation. Runtime data
and individual parameters are external, no cosmetic normals or materials.
"""
import bpy,numpy as np,sys,json
from pathlib import Path
from relief_refine import F,sha,helpers,snapshot,setstate
from relief_field import edges,quality
def same(a,b):
 if isinstance(a,np.ndarray):assert np.array_equal(a,b)
 elif isinstance(a,dict):
  assert a.keys()==b.keys()
  for k in a:same(a[k],b[k])
 elif isinstance(a,(tuple,list)):
  assert len(a)==len(b)
  for x,y in zip(a,b):same(x,y)
 else:assert a==b
def payload(o,R):
 m=o.data
 return ({a.name:(a.data_type,a.domain,R.attrvals(a)[1])for a in m.attributes if a.name!='position'and not a.name.startswith('.')and a.data_type in ('FLOAT','FLOAT_VECTOR','BYTE_COLOR','FLOAT_COLOR','INT','BOOLEAN','FLOAT2')},{u.name:np.array([tuple(q.uv)for q in u.data])for u in m.uv_layers},np.array([tuple(e.vertices)for e in m.edges]),np.array([(l.vertex_index,l.edge_index)for l in m.loops]),[(s.link,s.material)for s in o.material_slots],list(m.materials),[(g.name,g.lock_weight)for g in o.vertex_groups],[[(g.group,g.weight)for g in v.groups]for v in m.vertices])
def apply_relief(scene,prefix,config):
 c=config;R,A=helpers(c);assert scene.name.startswith(c['scene_number']+' |') and sha(c['native_path'])==c['native_sha256'] and sha(c['field_path'])==c['field_sha256'];a=np.load(c['native_path']);f=np.load(c['field_path']);D=f['delta'];locked=f['locked'];assert not np.any(D[locked]) and np.isfinite(D).all()
 bpy.context.window.scene=scene;bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study'];bpy.context.view_layer.update();o=scene.objects[prefix+' | '+F]
 assert o.data.users==1 and set(o.users_scene)=={scene} and not o.modifiers and not o.data.has_custom_normals and np.array_equal(np.array(o.matrix_world),np.eye(4));P,T,M,N=R.native(o,True);assert all(np.array_equal(x,y)for x,y in zip((P,T,M),(a[F+'__P'],a[F+'__T'],a[F+'__M'])))and D.shape==P.shape and np.max(np.linalg.norm(D,axis=1))<=c['max_displacement_mm']/1000
 for x in scene.objects:
  if x.type=='CURVES':
   ti=np.array([v.value for v in x.data.attributes['d33_attach_triangle'].data]);assert not np.any(D[T[ti]])
 assert not np.any(D[T[M!=0]])
 E=edges(T);ee=[e for e in sorted(E)if len(E[e])==2];ep=np.array([E[e]for e in ee]);wanted={tuple(e)for e in f['target_edge_ids']};target=np.array([e in wanted for e in ee]);assert target.sum()==len(wanted)
 K=o.data.shape_keys.key_blocks;name=c['new_key'];assert name not in K and o.data.shape_keys.use_relative and not o.data.shape_keys.animation_data;prior={k.name:np.array([tuple(p.co)for p in k.data])for k in K};vals={k.name:float(k.value)for k in K if k.name!='Basis'};meta={k.name:(k.relative_key.name,k.slider_min,k.slider_max,k.interpolation,k.vertex_group,k.mute)for k in K};raw=np.array([tuple(v.co)for v in o.data.vertices]);pay=payload(o,R);active=o.active_shape_key_index;old_keys=list(K.keys());states=json.load(open(c['states_path']))['states'];assert len(states)==c['expected_states']
 others={x.name:R.native(x,True)for x in scene.objects if x.type=='MESH'and x!=o};refs={n:R.tree(z)for n,z in others.items()};base=[]
 for st in states:
  setstate(o,vals,st);base.append(snapshot(R,o,refs,c))
 setstate(o,vals,{});assert np.array_equal(R.native(o)[0],P)
 k=o.shape_key_add(name=name,from_mix=False);k.relative_key=K['Basis'];k.slider_min=0.;k.slider_max=1.;k.data.foreach_set('co',(prior['Basis']+D).astype(np.float32).ravel());reports=[];used=np.linalg.norm(D,axis=1)>1.e-12
 for st,(Z,ss0,cc0,w0,b0)in zip(states,base):
  setstate(o,vals,st)
  for v in (0.,.5,1.,0.):
   k.value=v;bpy.context.view_layer.update();Q,ss,cc,w,b=snapshot(R,o,refs,c);assert np.array_equal(Q[1],T)and np.array_equal(Q[2],M)and np.array_equal(Q[0][~used],Z[0][~used]);err=float(np.max(np.linalg.norm(Q[0]-Z[0]-D*v,axis=1)));assert err<c['replay_tol_m']and np.array_equal(Q[0][locked],Z[0][locked]);assert ss==ss0,('nonincident self',st,v,ss-ss0);assert cc==cc0,('external contact',st,v,[(n,sorted(cc[n]-cc0[n]),sorted(cc0[n]-cc[n]))for n in cc if cc[n]!=cc0[n]]);R.witness_equal(w0,w,np.arange(len(T)),c['replay_tol_m']);R.witness_equal(b0,b,np.arange(len(T)),c['replay_tol_m'])
   if v==0.:assert np.array_equal(Q[0],Z[0])and np.array_equal(Q[3],Z[3])
   qq=quality(Z[0]*1000,T,(Q[0]-Z[0])*1000,ep,c,target);assert qq['pass'],('actual geometric quality',st,v,qq);reports.append({'state':st,'relief_value':v,'replay_error_m':err,'quality':qq,'self_pairs':len(ss),'external_pairs':sum(len(z)for z in cc.values()),'oral_tip_rays':len(w),'basal_rays':len(b)})
 setstate(o,vals,{});k.value=1.;bpy.context.view_layer.update();o.active_shape_key_index=active;same(pay,payload(o,R));assert np.array_equal(np.array([tuple(x.co)for x in o.data.vertices]),raw);assert list(K.keys())[:-1]==old_keys and not o.data.has_custom_normals
 for n,z in prior.items():
  q=K[n];assert np.array_equal(np.array([tuple(p.co)for p in q.data]),z) and (q.relative_key.name,q.slider_min,q.slider_max,q.interpolation,q.vertex_group,q.mute)==meta[n]
 for n,z in others.items():assert all(np.array_equal(x,y)for x,y in zip(z,R.native(scene.objects[n],True)))
 Q=R.native(o)[0];assert np.linalg.norm(Q-P-D,axis=1).max()<c['replay_tol_m']
 return {'decision':'PASS','new_key':name,'selected':1.,'old_keys_exact':True,'raw_exact':True,'state_count':len(reports),'moved_vertices':int(used.sum()),'max_move_m':float(np.linalg.norm(D,axis=1).max()),'reports':reports}
