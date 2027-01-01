"""Native guarded static supraorbital reconstruction; temporary field is tested before baking."""
import bpy,numpy as np,json,sys
from pathlib import Path
from supraorbital import F,edges,quality

def apply_supraorbital(scene,prefix,config):
 c=config;sys.path.insert(0,str(Path(c['helper_path']).resolve()));sys.path.insert(0,str(Path(c['relief_path']).resolve()));import refine_native as R;from relief_refine import basal;from apply_relief import payload,same
 bpy.context.window.scene=scene;bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study'];bpy.context.view_layer.update();o=scene.objects[prefix+' | '+F]
 assert o.data.users==1 and set(o.users_scene)=={scene} and not o.modifiers and not o.data.has_custom_normals and np.array_equal(np.array(o.matrix_world),np.eye(4))
 a=np.load(c['native_path']);f=np.load(c['field_path']);D=f['delta'];locked=f['locked'];P,T,M,N=R.native(o,True);assert all(np.array_equal(x,y) for x,y in zip((P,T,M),(a[F+'__P'],a[F+'__T'],a[F+'__M']))) and D.shape==P.shape and np.isfinite(D).all() and not np.any(D[locked]);assert not np.any(D[T[M!=0]])
 used=np.any(D!=0,axis=1);assert max(np.linalg.norm(D,axis=1))<=c['max_displacement_mm']*.001
 for layer in ('Scalp • strand groom','Lashes • strand groom','Brows • strand groom'):
  ob=scene.objects[prefix+' | '+layer];ti=np.array([v.value for v in ob.data.attributes['d33_attach_triangle'].data]);assert np.array_equal(a['host__'+layer],ti) or np.array_equal(np.unique(a['host__'+layer]),np.unique(ti))
  if layer!='Brows • strand groom':assert not np.any(D[T[ti]])
 K=o.data.shape_keys.key_blocks;assert o.data.shape_keys.use_relative and not o.data.shape_keys.animation_data;coords={k.name:np.array([tuple(v.co)for v in k.data])for k in K};vals={k.name:float(k.value)for k in K if k.name!='Basis'};meta={k.name:(k.relative_key.name,k.slider_min,k.slider_max,k.interpolation,k.vertex_group,k.mute)for k in K};raw=np.array([tuple(v.co)for v in o.data.vertices]);pay=payload(o,R);active=o.active_shape_key_index;old_keys=list(K.keys());states=json.load(open(c['states_path']))['states'];assert len(states)==c['expected_states'];es=edges(T);ep=np.asarray([es[e]for e in sorted(es)if len(es[e])==2]);identity=np.arange(len(T))
 others={x.name:R.native(x,True)for x in scene.objects if x.type=='MESH'and x!=o};refs={n:R.tree(z)for n,z in others.items()}
 def setstate(st):
  for n,v in vals.items():K[n].value=st.get(n,v)
  bpy.context.view_layer.update()
 def snap():
  Q=R.native(o,True);X=R.tree(Q);return Q,R.nonincident(X,Q[1]),{n:set(X.overlap(b))for n,b in refs.items()},R.witnesses({F:Q},{F:X},c),basal(R,X,Q[2],c)
 base=[]
 for st in states:setstate(st);base.append(snap())
 setstate({});assert np.array_equal(R.native(o)[0],P)
 k=o.shape_key_add(name=c['trial_key'],from_mix=False);k.relative_key=K['Basis'];k.slider_min=0;k.slider_max=1;k.data.foreach_set('co',(coords['Basis']+D).astype(np.float32).ravel())
 def verify(Z,ss0,cc0,w0,b0,v,st):
  Q,ss,cc,w,b=snap();assert np.array_equal(Q[1],T) and np.array_equal(Q[2],M) and np.array_equal(Q[0][~used],Z[0][~used]);err=float(np.linalg.norm(Q[0]-Z[0]-D*v,axis=1).max());assert err<c['replay_tol_m'] and np.array_equal(Q[0][locked],Z[0][locked]);assert ss==ss0,('self',st,v,sorted(ss-ss0));assert cc==cc0,('contact',st,v,[(n,len(cc[n]-cc0[n]),len(cc0[n]-cc[n]))for n in cc if cc[n]!=cc0[n]])
  cp=set(i for z in cc0.values()for i,j in z);assert not np.any(D[T[np.array(sorted(cp),int)]]),'contact parent moved'
  R.witness_equal(w0,w,identity,c['replay_tol_m']);R.witness_equal(b0,b,identity,c['replay_tol_m']);assert len(w)==len(w0) and len(b)==len(b0)
  if v==0.:assert np.array_equal(Q[0],Z[0]) and np.array_equal(Q[3],Z[3])
  qq=quality(Z[0]*1000,T,(Q[0]-Z[0])*1000,ep,c);assert qq['pass'],('quality',st,v,qq);return {'state':st,'value':v,'replay_m':err,'quality':qq,'self_pairs':len(ss),'external_pairs':sum(len(z)for z in cc.values()),'contact_parents_exact':len(cp),'oral_tip_rays':len(w),'basal_rays':len(b)},Q
 reports=[];selected=[]
 for st,Z in zip(states,base):
  setstate(st)
  for v in (0.,.25,.5,.75,1.,0.):
   k.value=v;bpy.context.view_layer.update();row,Q=verify(*Z,v,st);reports.append(row)
   if v==1.:selected.append(Q)
  print('D51_NATIVE_TRIAL',len(reports),flush=True)
 setstate({});k.value=0.;bpy.context.view_layer.update();o.shape_key_remove(k);K=o.data.shape_keys.key_blocks
 assert list(K.keys())==old_keys
 for n,C in coords.items():K[n].data.foreach_set('co',(C+D).astype(np.float32).ravel())
 o.data.vertices.foreach_set('co',(raw+D).astype(np.float32).ravel());o.data.update();bpy.context.view_layer.update();baked=[]
 for st,Z,Q1 in zip(states,base,selected):
  setstate(st);row,Q=verify(*Z,1.,st);row['trial_to_bake_replay_m']=float(np.linalg.norm(Q[0]-Q1[0],axis=1).max());assert row['trial_to_bake_replay_m']<c['replay_tol_m'];baked.append(row)
 setstate({});o.active_shape_key_index=active;same(pay,payload(o,R));actual={n:np.array([tuple(v.co)for v in K[n].data])for n in coords};keyerr=max(float(np.max(abs((actual[n]-actual['Basis'])-(coords[n]-coords['Basis']))))for n in coords);assert keyerr<c['replay_tol_m'];newraw=np.array([tuple(v.co)for v in o.data.vertices]);assert np.max(abs(newraw-raw-D))<c['replay_tol_m'];assert all((K[n].relative_key.name,K[n].slider_min,K[n].slider_max,K[n].interpolation,K[n].vertex_group,K[n].mute)==meta[n]for n in coords) and not o.data.has_custom_normals
 for n,Z in others.items():assert all(np.array_equal(x,y)for x,y in zip(Z,R.native(scene.objects[n],True)))
 return {'decision':'PASS','static_baked':True,'old_relative_delta_error_m':keyerr,'trial_state_count':len(reports),'baked_state_count':len(baked),'reports':reports,'baked':baked,'max_move_m':float(np.linalg.norm(D,axis=1).max()),'moved_vertices':int(used.sum()),'scope':'Static selected shape with separate B2 frame rebind required; old archive exact rollback, no live uncoupled shape key.'}
