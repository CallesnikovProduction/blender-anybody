import bpy,numpy as np,itertools,sys,json,hashlib
from pathlib import Path
from spatial_cage import displacement

def apply_spatial_cage(scene,prefix,config):
 c=config;sys.path.insert(0,str(Path(c['d44_helper'])));from apply_craniofacial import _helpers,quality,sha
 R=_helpers(c);bpy.context.window.scene=scene;bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study'];bpy.context.view_layer.update()
 o=scene.objects[prefix+' | '+R.F];assert o.data.users==1 and not o.modifiers and not o.data.has_custom_normals and np.array_equal(np.asarray(o.matrix_world),np.eye(4))
 ar=np.load(c['native_path']);assert sha(c['native_path'])==c['native_sha256'];P,T,M,N=R.native(o,True);assert np.array_equal(P,ar['P']) and np.array_equal(T,ar['T']) and np.array_equal(M,ar['M'])
 D=displacement(P,c['cage']);E=R.edges(T);boundary=np.unique(np.asarray([e for e,v in E.items() if len(v)==1]).ravel());lh=np.array([v.value for v in scene.objects[prefix+' | Lashes • strand groom'].data.attributes['d33_attach_triangle'].data]);locked=np.unique(np.r_[boundary,ar['E24_vertices'],T[ar['external_triangles']].ravel(),T[lh].ravel(),T[M!=0].ravel()]);assert np.all(D[locked]==0) and np.linalg.norm(D,axis=1).max()<=c['max_delta_m']
 lo=np.asarray(c['jacobian_min_m']);hi=np.asarray(c['jacobian_max_m']);grid=np.stack(np.meshgrid(*[np.linspace(a,b,n) for a,b,n in zip(lo,hi,c['jacobian_grid'])],indexing='ij'),axis=-1).reshape(-1,3);q=np.vstack([P,grid]);J=np.tile(np.eye(3),(len(q),1,1));h=c['jacobian_step_m']
 for k in range(3):
  e=np.eye(3)[k]*h;J[:,:,k]+=(displacement(q+e,c['cage'])-displacement(q-e,c['cage']))/(2*h)
 sv=np.linalg.svd(J,compute_uv=False);det=np.linalg.det(J);svP=sv[:len(P)];detP=det[:len(P)];assert svP.min()>=c['jacobian_sv_min'] and svP.max()<=c['jacobian_sv_max'] and detP.min()>=c['jacobian_det_min'] and det[len(P):].min()>0,('carrier Jacobian',svP.min(),svP.max(),detP.min());grid_sv=[float(sv[len(P):].min()),float(sv[len(P):].max())]
 K=o.data.shape_keys.key_blocks;saved={k.name:float(k.value) for k in K if k.name!='Basis'};assert all(saved[n]==0 for n in c['inactive_keys']);coords={k.name:np.array([tuple(v.co)for v in k.data]) for k in K};raw=np.array([tuple(v.co)for v in o.data.vertices]);meta={k.name:(k.relative_key.name,k.slider_min,k.slider_max,k.interpolation,k.vertex_group,k.mute)for k in K};attrs={a.name:R.attrvals(a)[1]for a in o.data.attributes if not a.name.startswith('.') and a.name!='position' and a.data_type in ('FLOAT','FLOAT_VECTOR','BYTE_COLOR','FLOAT_COLOR','INT','BOOLEAN','FLOAT2')};edges=np.asarray([tuple(e.vertices) for e in o.data.edges]);loops=np.asarray([(l.vertex_index,l.edge_index)for l in o.data.loops]);weights=[[(g.group,g.weight)for g in v.groups]for v in o.data.vertices];mat=[(s.link,s.material)for s in o.material_slots];fallback=list(o.data.materials);active=o.active_shape_key_index
 other={ob.name:R.native(ob,True)for ob in scene.objects if ob.type=='MESH' and ob!=o};trees={n:R.tree(a)for n,a in other.items()}
 states=[saved|dict(zip([c['N1'],c['purse']],v))for v in itertools.product((0.,.5,1.),repeat=2)]
 for k in saved:
  if k not in (c['N1'],c['purse'],*c['inactive_keys']):states.extend(saved|{k:v}for v in (0.,.5,1.))
 def snap():
  a=R.native(o,True);X=R.tree(a);return a,R.nonincident(X,a[1]),{n:set(X.overlap(t))for n,t in trees.items()},R.witnesses({R.F:a},{R.F:X},c)
 base=[]
 for st in states:
  for n,v in st.items():K[n].value=v
  bpy.context.view_layer.update();base.append(snap())
  points=base[-1][0][0];JJ=np.tile(np.eye(3),(len(points),1,1))
  for j in range(3):
   e=np.eye(3)[j]*h;JJ[:,:,j]+=(displacement(points+e,c['cage'])-displacement(points-e,c['cage']))/(2*h)
  ssj=np.linalg.svd(JJ,compute_uv=False);ddj=np.linalg.det(JJ);assert ssj.min()>=c['jacobian_sv_min'] and ssj.max()<=c['jacobian_sv_max'] and ddj.min()>=c['jacobian_det_min']
 for n,v in saved.items():K[n].value=v
 for n,A in coords.items():K[n].data.foreach_set('co',(A+D).astype(np.float32).ravel())
 o.data.vertices.foreach_set('co',(raw+D).astype(np.float32).ravel());o.data.update();bpy.context.view_layer.update()
 moved=np.linalg.norm(D,axis=1)>1.e-12;active_tri=moved[T].any(1);out=[]
 for st,(a0,ss0,cc0,w0) in zip(states,base):
  for n,v in st.items():K[n].value=v
  bpy.context.view_layer.update();a,ss,cc,w=snap();assert np.array_equal(a[1],T) and np.array_equal(a[2],M) and ss==ss0 and cc==cc0,('native contacts',st)
  err=float(np.max(np.linalg.norm(a[0]-a0[0]-D,axis=1)));assert err<1.e-7 and np.array_equal(a[0][locked],a0[0][locked]);qr=quality(a0[0],T,a[0]-a0[0],c,E,active_tri)
  skin=0;depth=0.
  for i,(u,v) in enumerate(zip(w0,w)):
   if u is None or v is None:assert u==v;continue
   assert u[1]==v[1] and u[2]==v[2],('first hit parent/role',st,i,u,v)
   dy=abs(u[0]-v[0]);f=u[2]
   if u[1]!=0 or not active_tri[f] or i>=3321:assert dy<1.e-7,('protected oral/tip depth',st,i,dy)
   else:assert dy<=c['skin_witness_depth_max_m'];skin+=int(dy>1.e-7);depth=max(depth,dy)
  out.append({'state':st,'replay_m':err,'skin_depth_changed_rows':skin,'max_skin_depth_m':depth,**qr})
 for n,v in saved.items():K[n].value=v
 bpy.context.view_layer.update();o.active_shape_key_index=active;new={n:np.array([tuple(v.co)for v in K[n].data])for n in coords};keyerr=max(np.max(abs((new[n]-new['Basis'])-(coords[n]-coords['Basis'])))for n in coords);rawnew=np.array([tuple(v.co)for v in o.data.vertices]);assert keyerr<1.e-7 and np.max(abs(rawnew-raw-D))<1.e-7
 assert all((K[n].relative_key.name,K[n].slider_min,K[n].slider_max,K[n].interpolation,K[n].vertex_group,K[n].mute)==meta[n] for n in coords) and all(np.array_equal(R.attrvals(o.data.attributes[n])[1],v)for n,v in attrs.items()) and np.array_equal(edges,np.asarray([tuple(e.vertices)for e in o.data.edges]))and np.array_equal(loops,np.asarray([(l.vertex_index,l.edge_index)for l in o.data.loops])) and weights==[[(g.group,g.weight)for g in v.groups]for v in o.data.vertices] and mat==[(s.link,s.material)for s in o.material_slots] and fallback==list(o.data.materials) and not o.data.has_custom_normals
 for n,a0 in other.items():assert all(np.array_equal(x,y)for x,y in zip(R.native(scene.objects[n],True),a0))
 return {'decision':'PASS','static':True,'states':out,'state_count':len(out),'max_relative_key_error_m':float(keyerr),'max_delta_m':float(np.linalg.norm(D,axis=1).max()),'moved_gt_0p05mm':int(np.count_nonzero(np.linalg.norm(D,axis=1)>.00005)),'carrier_jacobian_sv_minmax':[float(svP.min()),float(svP.max())],'carrier_jacobian_det_minmax':[float(detP.min()),float(detP.max())],'grid_sv_minmax':grid_sv,'grid_det_minmax':[float(det[len(P):].min()),float(det[len(P):].max())],'scope':'Static tested carrier states only; positive sampled grid determinant is not a global diffeomorphism proof.','locked_count':len(locked)}
