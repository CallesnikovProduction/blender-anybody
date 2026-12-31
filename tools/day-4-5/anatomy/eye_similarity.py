import bpy,numpy as np,itertools,sys
from pathlib import Path

def smooth(x):
 r=np.clip(x,0.,1.);return r*r*r*(10+r*(-15+6*r))
def map_skin(P,centers,boxes,scale,weights=False):
 p=np.asarray(P,dtype=float)*1000.;D=np.zeros_like(p);ws=[]
 for C,(lo,hi,fl,fh) in zip(centers,boxes):
  lo=np.asarray(lo);hi=np.asarray(hi);fl=np.asarray(fl);fh=np.asarray(fh);w=np.prod(smooth((p-(lo-fl))/fl)*smooth((hi+fh-p)/fh),axis=1);ws.append(w);D+=(scale-1.)*(p-C*1000.)*w[:,None]
 assert np.max(ws[0]*ws[1])<1.e-14
 return (P+D/1000.,np.asarray(ws)) if weights else P+D/1000.

def apply_eye_similarity(scene,prefix,config):
 c=config;sys.path.insert(0,str(Path(c['d44_helper'])));from apply_craniofacial import _helpers,quality,sha
 R=_helpers(c);bpy.context.window.scene=scene;bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study'];bpy.context.view_layer.update();s=float(c['scale']);assert 1.05<=s<=1.08 and s==c['selected_scale'];boxes=c['boxes_mm']
 o=scene.objects[prefix+' | '+R.F];assert o.data.users==1 and not o.modifiers and not o.data.has_custom_normals and np.array_equal(np.asarray(o.matrix_world),np.eye(4));P,T,M,N=R.native(o,True);ar=np.load(c['native_path']);assert sha(c['native_path'])==c['native_sha256'] and np.array_equal(P,ar['P']) and np.array_equal(T,ar['T']) and np.array_equal(M,ar['M'])
 eye={side:[prefix+' | '+r+' '+side for r in c['ocular_roles']]for side in ('R','L')};other={ob.name:R.native(ob,True)for ob in scene.objects if ob.type=='MESH' and ob!=o};trees={n:R.tree(a)for n,a in other.items()};centers=np.asarray([(other[eye[k][0]][0].min(0)+other[eye[k][0]][0].max(0))*.5 for k in ('R','L')]);names=sum(eye.values(),[]);oldpairs={(x,y):set(trees[x].overlap(trees[y]))for x,y in itertools.combinations(names,2)}
 def payload(ob):
  return ({a.name:(a.data_type,a.domain,R.attrvals(a)[1])for a in ob.data.attributes if not a.name.startswith('.') and a.name!='position' and a.data_type in ('FLOAT','FLOAT_VECTOR','BYTE_COLOR','FLOAT_COLOR','INT','BOOLEAN','FLOAT2')},{u.name:np.array([tuple(v.uv)for v in u.data])for u in ob.data.uv_layers},np.asarray([tuple(e.vertices)for e in ob.data.edges]),np.asarray([(l.vertex_index,l.edge_index)for l in ob.data.loops]),[(m.link,m.material)for m in ob.material_slots],list(ob.data.materials))
 def exact(a,b):
  if isinstance(a,np.ndarray):assert np.array_equal(a,b)
  elif isinstance(a,dict):
   assert a.keys()==b.keys()
   for k in a:exact(a[k],b[k])
  elif isinstance(a,(list,tuple)):
   assert len(a)==len(b)
   for x,y in zip(a,b):exact(x,y)
  else:assert a==b
 oldpayload={n:payload(scene.objects[n])for n in [o.name,*names]};K=o.data.shape_keys.key_blocks;saved={k.name:float(k.value) for k in K if k.name!='Basis'};assert all(saved[n]==0 for n in c['inactive_keys']);coords={k.name:np.asarray([tuple(v.co)for v in k.data])for k in K};meta={k.name:(k.relative_key.name,k.slider_min,k.slider_max,k.interpolation,k.vertex_group,k.mute)for k in K};raw=np.asarray([tuple(v.co)for v in o.data.vertices]);groups=[[(g.group,g.weight)for g in v.groups]for v in o.data.vertices];active=o.active_shape_key_index
 states=[saved|dict(zip([c['N1'],c['purse']],v))for v in itertools.product((0.,.5,1.),repeat=2)]
 for k in saved:
  if k not in (c['N1'],c['purse'],*c['inactive_keys']):states.extend(saved|{k:v}for v in (0.,.5,1.))
 lash=scene.objects[prefix+' | Lashes • strand groom'];lh=np.asarray([x.value for x in lash.data.attributes['d33_attach_triangle'].data]);ls=np.asarray([x.value for x in lash.data.attributes['d33_side'].data]);e24=ar['E24_vertices'];locked_eye=[set(e24[P[e24,0]<0])|set(T[lh[ls==0]].ravel()),set(e24[P[e24,0]>0])|set(T[lh[ls==1]].ravel())];locked_out=set(T[M!=0].ravel())
 def snap(trees):
  a=R.native(o,True);X=R.tree(a);return a,R.nonincident(X,a[1]),{n:set(X.overlap(t))for n,t in trees.items()},R.witnesses({R.F:a},{R.F:X},c)
 base=[]
 for st in states:
  for n,v in st.items():K[n].value=v
  bpy.context.view_layer.update();q=snap(trees);base.append(q)
  for n,pairs in q[2].items():
   ids=set(T[np.asarray([i for i,j in pairs],int)].ravel());k=0 if n in eye['R'] else (1 if n in eye['L'] else -1)
   if k>=0:locked_eye[k]|=ids
   else:locked_out|=ids
 ids=[np.asarray(sorted(v),int)for v in locked_eye];outside=np.asarray(sorted(locked_out),int);assert not set(ids[0])&set(ids[1]);assert not set(np.r_[*ids])&set(outside)
 for a0,_,_,_ in base:
  mp,w=map_skin(a0[0],centers,boxes,s,True)
  for i,ii in enumerate(ids):assert np.all(w[i,ii]==1.) and np.max(abs(mp[ii]-(centers[i]+s*(a0[0][ii]-centers[i]))))<1.e-12
  assert np.array_equal(mp[outside],a0[0][outside])
 for i,side in enumerate(('R','L')):
  for n in eye[side]:
   ob=scene.objects[n];assert ob.data.users==1 and not ob.data.shape_keys and not ob.modifiers and np.array_equal(np.asarray(ob.matrix_world),np.eye(4));q=centers[i]+s*(other[n][0]-centers[i]);ob.data.vertices.foreach_set('co',q.astype(np.float32).ravel());ob.data.update()
 for n,x in coords.items():K[n].data.foreach_set('co',map_skin(x,centers,boxes,s).astype(np.float32).ravel())
 o.data.vertices.foreach_set('co',map_skin(raw,centers,boxes,s).astype(np.float32).ravel());o.data.update();bpy.context.view_layer.update()
 other1={n:R.native(scene.objects[n],True)for n in other};trees1={n:R.tree(a)for n,a in other1.items()};role_report={}
 for i,side in enumerate(('R','L')):
  for n in eye[side]:
   a,b=other[n],other1[n];err=float(np.max(np.linalg.norm(b[0]-(centers[i]+s*(a[0]-centers[i])),axis=1)));assert err<c['replay_tol_m'] and np.array_equal(a[1],b[1]) and np.array_equal(a[2],b[2]);exact(oldpayload[n],payload(scene.objects[n]));role_report[n]={'similarity_error_m':err}
 for n,a in other.items():
  if n not in names:assert all(np.array_equal(x,y)for x,y in zip(a,other1[n]))
 changes=[(x,y,len(p),len(q),len(q-p),len(p-q)) for (x,y),p in oldpairs.items() if (q:=set(trees1[x].overlap(trees1[y])))!=p];assert not changes,('actual ocular inter-role pair drift',changes)
 E=R.edges(T);out=[]
 for st,(a0,ss0,cc0,w0) in zip(states,base):
  for n,v in st.items():K[n].value=v
  bpy.context.view_layer.update();a,ss,cc,w=snap(trees1);assert ss==ss0 and cc==cc0,('actual contact drift',st,[(n,len(cc[n]-cc0[n]),len(cc0[n]-cc[n]))for n in cc if cc[n]!=cc0[n]])
  R.witness_equal(w0,w,np.arange(len(T)),1.e-7);expected=map_skin(a0[0],centers,boxes,s);err=float(np.linalg.norm(a[0]-expected,axis=1).max());assert err<c['replay_tol_m'] and np.array_equal(a[0][outside],a0[0][outside]) and np.array_equal(a[1],T)and np.array_equal(a[2],M)
  ee=[]
  for i,ii in enumerate(ids):ee.append(float(np.linalg.norm(a[0][ii]-(centers[i]+s*(a0[0][ii]-centers[i])),axis=1).max()));assert ee[-1]<c['replay_tol_m']
  D=a[0]-a0[0];qr=quality(a0[0],T,D,c,E,(np.linalg.norm(D,axis=1)>1.e-12)[T].any(1));out.append({'state':st,'map_pose_error_m':err,'eye_plateau_errors_m':ee,**qr})
 for n,v in saved.items():K[n].value=v
 bpy.context.view_layer.update();o.active_shape_key_index=active;assert all((K[n].relative_key.name,K[n].slider_min,K[n].slider_max,K[n].interpolation,K[n].vertex_group,K[n].mute)==meta[n] for n in coords) and groups==[[(g.group,g.weight)for g in v.groups]for v in o.data.vertices];exact(oldpayload[o.name],payload(o))
 return {'decision':'PASS','static':True,'scale':s,'centers_m':centers.tolist(),'protected_eye_counts':[len(q)for q in ids],'states':out,'state_count':len(out),'ocular_similarity':role_report,'mouth_tip_firsthit_exact':True,'old_contact_pairs_exact':True}
