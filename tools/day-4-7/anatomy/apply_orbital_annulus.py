import bpy,numpy as np,sys,itertools,json,hashlib
from pathlib import Path
from orbital_annulus import adjacency,quality,F
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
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
 m=o.data;return ({a.name:(a.data_type,a.domain,R.attrvals(a)[1])for a in m.attributes if a.name!='position' and not a.name.startswith('.') and a.data_type in ('FLOAT','FLOAT_VECTOR','BYTE_COLOR','FLOAT_COLOR','INT','BOOLEAN','FLOAT2')},{u.name:np.array([tuple(q.uv)for q in u.data])for u in m.uv_layers},np.array([tuple(e.vertices)for e in m.edges]),np.array([(l.vertex_index,l.edge_index)for l in m.loops]),[(s.link,s.material)for s in o.material_slots],list(m.materials),[(g.name,g.lock_weight)for g in o.vertex_groups],[[(g.group,g.weight)for g in v.groups]for v in m.vertices])
def apply_annulus(scene,prefix='D47',config=None):
 c=config;sys.path.insert(0,str(Path(c['helper_path']).resolve()));import refine_native as R
 assert scene.name.startswith('34 |') and sha(c['native_path'])==c['native_sha256'] and sha(c['field_path'])==c['field_sha256'];a=np.load(c['native_path']);v=np.load(c['field_path']);D=v['delta'];folds={k:v['fold_'+k]for k in 'RL'}
 bpy.context.window.scene=scene;bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study'];bpy.context.view_layer.update();o=scene.objects[prefix+' | '+F];assert o.data.users==1 and set(o.users_scene)=={scene} and not o.modifiers and not o.data.has_custom_normals and np.array_equal(np.array(o.matrix_world),np.eye(4));P,T,M,N=R.native(o,True);assert all(np.array_equal(x,y)for x,y in zip((P,T,M),(a[F+'__P'],a[F+'__T'],a[F+'__M']))) and D.shape==P.shape
 _,ed=adjacency(T);lock=set(T[M!=0].ravel());host={}
 for x in scene.objects:
  if x.type!='CURVES':continue
  ti=np.array([q.value for q in x.data.attributes['d33_attach_triangle'].data]);host[x.name]=ti
  if 'Lashes' not in x.name:lock|=set(T[ti].ravel())
 canthi=set(np.r_[folds['R'][0,[0,32]],folds['L'][0,[0,32]]]);lock|=canthi;assert np.all(D[list(lock)]==0.)
 P0=P.copy();affected=np.linalg.norm(D,axis=1)>1.e-12;assert np.all(M[affected[T].any(1)]==0);K=o.data.shape_keys.key_blocks;assert K and o.data.shape_keys.use_relative;coords={k.name:np.array([tuple(p.co)for p in k.data])for k in K};meta={k.name:(k.relative_key.name,k.slider_min,k.slider_max,k.interpolation,k.vertex_group,k.mute)for k in K};raw=np.array([tuple(x.co)for x in o.data.vertices]);pv=payload(o,R);active=o.active_shape_key_index;values={k.name:float(k.value)for k in K};states=json.loads(Path(c['states_path']).read_text())['states'];assert len(states)==15
 others={x.name:R.native(x,True)for x in scene.objects if x.type=='MESH' and x!=o};tr={n:R.tree(z)for n,z in others.items()};eye={k:[prefix+' | Scleral volume '+k,prefix+' | Corneal shell '+k]for k in 'RL'};allowed={};outer={}
 for s,rr in folds.items():
  ids=set(rr[:3].ravel());allowed[s]={i for i,t in enumerate(T)if set(t)<=ids};outer[s]=[tr[eye[s][0]],R.tree((others[eye[s][1]][0],others[eye[s][1]][1][others[eye[s][1]][2]==0],None,None))]
  assert allowed[s] and not any(M[i]!=0 for i in allowed[s]);assert np.all(D[rr[:,[0,32]]]==0)
 def setstate(st):
  for n,val in values.items():K[n].value=st.get(n,val)
  bpy.context.view_layer.update()
 def seat(P,s):
  ids=folds[s][:3].ravel();y=[];near=[]
  for p in P[ids]:
   h=[b.ray_cast((float(p[0]),-.15,float(p[2])),(0,1,0),.3)[0]for b in outer[s]];h=[q for q in h if q is not None];assert h,('shell ray absent',s,p.tolist());y.append((p[1]-min(float(q.y)for q in h))*1000.)
   nearest=[b.find_nearest(tuple(p))for b in outer[s]];nearest=[z for z in nearest if z[0] is not None];h,n,i,d=min(nearest,key=lambda q:q[3]);near.append(float((p-np.array(h))@np.array(n))*1000.)
  return np.array(y).reshape(3,64),np.array(near).reshape(3,64)
 def snap():
  A=R.native(o,True);X=R.tree(A);return A,R.nonincident(X,T),{n:set(X.overlap(b))for n,b in tr.items()},R.witnesses({F:A},{F:X},c),{s:seat(A[0],s)for s in 'RL'}
 base=[]
 for st in states:setstate(st);base.append(snap())
 setstate({});assert np.array_equal(R.native(o)[0],P0)
 for k,q in coords.items():K[k].data.foreach_set('co',(q+D).astype(np.float32).ravel())
 o.data.vertices.foreach_set('co',(raw+D).astype(np.float32).ravel());o.data.update();bpy.context.view_layer.update();reports=[]
 for st,(old,ss0,cc0,w0,seat0) in zip(states,base):
  setstate(st);A,ss,cc,w,seats=snap();assert np.array_equal(A[1],T)and np.array_equal(A[2],M)and np.array_equal(A[0][~affected],old[0][~affected]);err=float(np.linalg.norm(A[0]-old[0]-D,axis=1).max());assert err<1.e-7;assert ss==ss0,('self',st,len(ss-ss0),len(ss0-ss));R.witness_equal(w0,w,np.arange(len(T)),1.e-7)
  qq=quality(old[0]*1000,A[0]*1000,T,D*1000,ed,folds);ann,ext=qq['ann'],qq['outer'];assert ann['area'][0]>=.40 and ann['area'][1]<=2.5 and ann['principal'][0]>=.40 and ann['principal'][1]<=2.5 and ann['min_dot']>0 and not qq['new_over90'],('annular quality',st,qq);assert ext['area'][0]>=.70 and ext['area'][1]<=1.35 and ext['principal'][0]>=.76 and ext['principal'][1]<=1.30 and ext['min_dot']>0 and qq['outside_growth']<=10.,('outer quality',st,qq);assert all(x['ex'][0]-x['ex'][1]>=8 for x in qq['rings'].values())
  ocular={};en=set(sum(eye.values(),[]));assert all(cc[n]==cc0[n]for n in cc if n not in en),('nonocular contact',st,[(n,len(cc[n]-cc0[n]),len(cc0[n]-cc[n]))for n in cc if n not in en and cc[n]!=cc0[n]])
  for s,names in eye.items():
   oldparents={i for n in names for i,j in cc0[n]};newparents={i for n in names for i,j in cc[n]};assert all(i in allowed[s]for n in names for i,j in cc[n]^cc0[n]),('outside approved fold contact',st,s,[(n,sorted((cc[n]^cc0[n]))[:20])for n in names]);assert len(newparents-oldparents)<=2 and len(oldparents-newparents)<=2,('union fold parent gain/loss',st,s,sorted(newparents-oldparents),sorted(oldparents-newparents))
   b0,n0=seat0[s];b1,n1=seats[s];assert np.max(abs(b1-b0))<=.04 and np.max(abs(n1-n0))<=.10,('seat drift',st,s,float(np.max(abs(b1-b0))),float(np.max(abs(n1-n0))));assert not np.any((abs(b0)>.015)&(b0*b1<=0)) and not np.any((abs(n0)>.015)&(n0*n1<=0)),('robust seating sign',st,s);m=b0[2]>.015;assert np.all(b1[2,m]>=np.minimum(.020,.35*b0[2,m])),('R2 positive seating',st,s)
   m=(b0[1]<-.015)&(b0[2]>.015);assert np.all((b1[1,m]<0)&(b1[2,m]>0)),('wedge continuity',st,s)
   ocular[s]={'old_parent_count':len(oldparents),'new_parent_count':len(newparents),'new_parent_ids':sorted(newparents-oldparents),'lost_parent_ids':sorted(oldparents-newparents),'front_depth_drift_mm':float(np.max(abs(b1-b0))),'nearest_signed_drift_mm':float(np.max(abs(n1-n0))),'stable_wedge_stations':int(m.sum())}
  reports.append({'state':st,'replay_error_m':err,'quality':qq,'physical_contact':ocular})
 setstate({});o.active_shape_key_index=active;same(pv,payload(o,R));assert not o.data.has_custom_normals and np.array_equal(np.array([tuple(q.co)for q in o.data.vertices]),(raw+D).astype(np.float32));newkeys={k.name:np.array([tuple(p.co)for p in k.data])for k in K};err=0.
 for k in K:
  n=k.name;assert np.array_equal(newkeys[n],(coords[n]+D).astype(np.float32)) and (k.relative_key.name,k.slider_min,k.slider_max,k.interpolation,k.vertex_group,k.mute)==meta[n];rel=k.relative_key.name;err=max(err,float(np.max(abs((newkeys[n]-newkeys[rel])-(coords[n]-coords[rel])))))
 assert err<=1.e-8
 for n,A in others.items():assert all(np.array_equal(x,y)for x,y in zip(A,R.native(scene.objects[n],True)))
 Q=R.native(o)[0];lash=next(x for x in scene.objects if x.type=='CURVES'and 'Lashes' in x.name);ti=host[lash.name];return {'decision':'PASS','states':reports,'static_bake':True,'max_relative_key_error_m':err,'moved_vertex_count':int(affected.sum()),'max_move_m':float(np.linalg.norm(D,axis=1).max()),'old_triangles_identity':True,'lash_host_triangles':ti.tolist(),'lash_old_vertices_m':P0[T[ti]].tolist(),'lash_new_vertices_m':Q[T[ti]].tolist(),'groom_parent_mapping':'identity, same native ordered triangles; physical shaft frame rebind required before dressed promotion'}
