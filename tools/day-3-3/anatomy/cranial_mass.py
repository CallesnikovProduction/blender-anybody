"""D33 coordinated upper cranial mass study. Shared native-world deformation
of FaceFit and support; frame/anchors from native source, no private reference marks.
A shape-key alternative, not a reconstruction of hidden individual skull dimensions."""
import bpy,numpy as np,collections
from mathutils import Vector
from mathutils.bvhtree import BVHTree
FACE='FaceFit and folded lid margins';SUPPORT='Cranial vault and cervical support'
KEY='D33 | Upper cranial volume • posterior balance'
def smooth(x):
 x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))
def field(p,c):
 """C2 vertical activation with smooth AP/transverse mass distribution."""
 x,y,z=np.asarray(p).T;a,b=c['z_band_m'];xa=c['x_center_m'];yc=c['ap_center_m']
 w=smooth((z-a)/(b-a))
 g=c['min_x_weight']+(1-c['min_x_weight'])*np.exp(-((x-xa)/c['x_sigma_m'])**2)
 h=c['min_ap_weight']+(1-c['min_ap_weight'])*np.exp(-((y-yc)/c['ap_sigma_m'])**2)
 d=np.zeros_like(p,dtype=float);d[:,2]=c['lift_m']*w*g*h
 return d
def base(o):
 q=o.data.shape_keys.key_blocks[0].data if o.data.shape_keys else o.data.vertices
 return np.array([o.matrix_world@x.co for x in q],float)
def native(o):
 e=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=e.to_mesh()
 try:
  m.calc_loop_triangles();P=np.array([e.matrix_world@v.co for v in m.vertices],float);F=np.array([tuple(t.vertices) for t in m.loop_triangles],int)
  N=np.zeros_like(P);M=e.matrix_world.to_3x3().inverted_safe().transposed()
  for l,n in zip(m.loops,m.corner_normals):N[l.vertex_index]+=np.array(M@n.vector)
  N/=np.maximum(np.linalg.norm(N,axis=1)[:,None],1e-30)
  return P,F,N
 finally:e.to_mesh_clear()
def tree(p,f):return BVHTree.FromPolygons(p,f,all_triangles=True)
def nonincident(t,f):
 a=[set(x) for x in f];return {(i,j) for i,j in t.overlap(t) if i<j and not a[i]&a[j]}
def seam_edges(p,f,q,g,fi,si):
 a={int(i):int(j) for i,j in zip(fi,si)}
 def edges(f,ids):
  out={}
  for k,t in enumerate(f):
   for i,j in zip(t,np.roll(t,-1)):
    if i in ids and j in ids:out[tuple(sorted((int(i),int(j))))]=k
  return out
 E=edges(f,set(fi));H=edges(g,set(si));vals=[];mids=[]
 def n(v,t):
  a=np.cross(v[t[1]]-v[t[0]],v[t[2]]-v[t[0]]);return a/max(np.linalg.norm(a),1e-30)
 for (i,j),k in sorted(E.items()):
  h=H.get(tuple(sorted((a[i],a[j]))))
  if h is not None:vals.append(np.degrees(np.arccos(np.clip(n(p,f[k])@n(q,g[h]),-1,1))));mids.append((p[i]+p[j])*.5)
 return np.array(vals),np.array(mids)
def prepare(scene,prefix,config):
 if bpy.context.window.scene!=scene:raise ValueError('Select target scene before prepare')
 os=[scene.objects[prefix+' | '+n] for n in (FACE,SUPPORT)];B=[base(o) for o in os];M=[native(o) for o in os];G=[field(p,config) for p in B]
 group=os[1].vertex_groups.get('FaceRim_36_original_indices')
 if group is None:raise ValueError('Missing native seam interface')
 si=np.array([v.index for v in os[1].data.vertices if any(g.group==group.index and g.weight>0 for g in v.groups)])
 dd=np.linalg.norm(B[1][si,None]-B[0][None,:],axis=2);fi=dd.argmin(1)
 if len(si)!=36 or len(set(fi))!=len(si) or dd.min(1).max()>config['seam_tol_m']:raise ValueError('Unexpected face/support seam')
 # One common displacement at both members of each indexed seam; original offset retained.
 both=field((B[0][fi]+B[1][si])*.5,config);G[0][fi]=both;G[1][si]=both
 deps=[(o.name,native(o)[:2]) for o in scene.objects if o.type=='MESH' and o not in os and o.name.startswith(prefix+' | ')]
 T=[tree(*m[:2]) for m in M];DT=[(n,tree(*v)) for n,v in deps]
 return dict(objects=os,basis=B,native=M,field=G,seam=(fi,si),trees=T,static=DT)
def clipped_volume(p,f,z):
 # Signed tetrahedra of exact triangle clipping above a plane. The planar
 # cap has zero contribution relative to this plane; seam offset is negligible.
 total=0.;anchor=np.array([0.,0.,z])
 for tri in p[f]:
  q=[]
  for a,b in zip(tri,np.roll(tri,-1,axis=0)):
   x=a[2]-z;y=b[2]-z
   if x>=0:q.append(a-anchor)
   if (x>=0)!=(y>=0):q.append(a+x/(x-y)*(b-a)-anchor)
  if len(q)>=3:
   for j in range(1,len(q)-1):total+=q[0]@np.cross(q[j],q[j+1])/6
 return total
def top_metrics(p,f,c):
 zmax=float(p[:,2].max());zcut=c['z_band_m'][0];T=tree(p,f)
 ys=np.arange(-40,111,5);xs=np.arange(-65,66,5);Z=np.full((len(ys),len(xs)),np.nan)
 for iy,y in enumerate(ys):
  for ix,x in enumerate(xs):
   q,n,i,d=T.ray_cast(Vector((x/1000,y/1000,.25)),Vector((0,0,-1)),.2)
   if q is not None:Z[iy,ix]=q.z*1e3
 a,b,d=p[f].transpose(1,0,2);n=np.cross(b-a,d-a);area=np.linalg.norm(n,axis=1);nz=n[:,2]/np.maximum(area,1e-20);mid=(a+b+d)/3.
 high=mid[:,2]>zmax-.020
 return {'peak_world_mm':(p[np.argmax(p[:,2])]*1000).tolist(),'high_flat_area_mm2':float(area[high&(nz>.96)].sum()*.5e6),'top_grid_n_within_2mm':int(np.sum(Z>=zmax*1e3-2)),'top_grid_n_within_5mm':int(np.sum(Z>=zmax*1e3-5)),'upper_volume_above_cut_mm3':float(clipped_volume(p,f,zcut)*1e9),'top_X_mm':xs.tolist(),'top_Y_mm':ys.tolist(),'top_Z_mm':np.where(np.isnan(Z),-999,Z).tolist()}
def validate(plan,config):
 M=plan['native'];B=plan['basis'];G=plan['field'];P=[m[0] for m in M];F=[m[1] for m in M];T=plan['trees'];fi,si=plan['seam'];Q=[p+d for p,d in zip(P,G)];U=[tree(q,f) for q,f in zip(Q,F)]
 out={'parts':[],'errors':[]}
 for k,(p,q,f,d) in enumerate(zip(P,Q,F,G)):
  active=np.linalg.norm(d,axis=1)>1e-12
  if np.any(np.linalg.norm(B[k]-p,axis=1)[active]>1e-7):out['errors'].append('Existing active shape key touched')
  # Anatomy stays same topology; evaluate actual triangle deformation quality.
  def normals(x):
   a=x[f];return np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
  a,b=normals(p),normals(q);am,bm=np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1);changed=active[f].any(1);nz=changed&(am>1e-12)
  area=float(np.min(bm[nz]/am[nz])) if nz.any() else 1.
  maxarea=float(np.max(bm[nz]/am[nz])) if nz.any() else 1.
  normal=float(np.min(np.sum(a[nz]*b[nz],axis=1)/np.maximum(am[nz]*bm[nz],1e-30))) if nz.any() else 1.
  self_=nonincident(U[k],f)-nonincident(T[k],f);contacts={};bad=0;contactmove=0.
  for name,t in plan['static']:
   old=set(T[k].overlap(t));new=set(U[k].overlap(t))
   if old:
    ids=np.unique(f[[i for i,j in old]].ravel());contactmove=max(contactmove,float(np.linalg.norm(d[ids],axis=1).max()))
   if old or new:contacts[name]=[len(old),len(new),len(new-old),len(old-new)]
   bad+=len(old-new)+len(new-old)
  out['parts'].append({'changed':int(active.sum()),'bounds_affected_mm':(np.array([p[active].min(0),p[active].max(0)])*1e3).tolist() if active.any() else None,'max_mm':float(np.linalg.norm(d,axis=1).max()*1e3),'min_area_ratio':area,'max_area_ratio':maxarea,'min_normal_dot':normal,'new_nonincident':len(self_),'static_contacts':contacts,'max_static_contact_delta_mm':contactmove*1000})
  if area<config['min_area_ratio'] or maxarea>config['max_area_ratio'] or normal<config['min_normal_dot'] or self_ or bad or contactmove>1e-10:out['errors'].append('Component mesh/contact '+str(k))
 a,b=set(T[0].overlap(T[1])),set(U[0].overlap(U[1]));smap={int(i):int(j) for i,j in zip(fi,si)}
 bad=[(i,j) for i,j in b-a if not ({smap[k] for k in F[0][i] if k in smap}&set(F[1][j]))]
 seam=float(np.max(np.linalg.norm((Q[0][fi]-Q[1][si])-(P[0][fi]-P[1][si]),axis=1)))
 ao,mid=seam_edges(P[0],F[0],P[1],F[1],fi,si);an,_=seam_edges(Q[0],F[0],Q[1],F[1],fi,si)
 grow=float(np.max(an-ao));top=mid[:,2]>config['z_band_m'][0]
 out.update(new_cross_nonseam=len(bad),seam_delta_error_um=seam*1e6,max_seam_angle_growth_deg=grow,old_seam_upper_angles_deg=ao[top].tolist(),new_seam_upper_angles_deg=an[top].tolist())
 if bad or seam>config['seam_tol_m'] or grow>config['max_seam_angle_growth_deg']:out['errors'].append('Shared seam')
 # Explicit protected eye group and all native E24 anchors.
 eids=[v.index for v in plan['objects'][0].data.vertices if any(g.weight>0 for g in v.groups)]
 out['protected_eye_vertices']=len(eids);out['eye_vertices_exact']=bool(np.array_equal(Q[0][eids],P[0][eids]))
 if not out['eye_vertices_exact']:out['errors'].append('Eye margin moved')
 f=np.vstack((F[0],F[1]+len(P[0])));p=np.vstack(P);q=np.vstack(Q)
 out['old_cranial']=top_metrics(p,f,config);out['new_cranial']=top_metrics(q,f,config)
 return Q,out
def apply_anatomy(scene,prefix='D33',config=None):
 if config is None or not scene.name.startswith('19 |'):raise ValueError('Isolated Scene19 and native config required')
 if config['lift_m']<=0:raise ValueError('Expected positive bounded cranial correction')
 w=bpy.context.window;prev=w.scene;w.scene=scene;bpy.context.view_layer.update();made=[]
 try:
  plan=prepare(scene,prefix,config);Q,report=validate(plan,config)
  if report['errors']:raise ValueError(report)
  for o in plan['objects']:
   if set(o.users_scene)!={scene} or o.data.users!=1 or (o.data.shape_keys and KEY in o.data.shape_keys.key_blocks):raise ValueError('Shared or already edited anatomy')
  for o,d in zip(plan['objects'],plan['field']):
   if not o.data.shape_keys:made.append((o,o.shape_key_add(name='Basis',from_mix=False)))
   key=o.data.shape_keys.key_blocks[0];P=np.array([v.co[:] for v in key.data],float);inv=np.array(o.matrix_world.inverted().to_3x3(),float)
   k=o.shape_key_add(name=KEY,from_mix=False);made.append((o,k));k.relative_key=key
   k.data.foreach_set('co',(P+d@inv.T).astype(np.float32).ravel());k.slider_min=0.;k.slider_max=1.;k.value=1.
  bpy.context.view_layer.update();actual=[native(o) for o in plan['objects']]
  err=max(float(np.linalg.norm(m[0]-q,axis=1).max()) for m,q in zip(actual,Q));fi,si=plan['seam'];M=plan['native']
  def ang(a,b):return np.degrees(np.arccos(np.clip(np.sum(a*b,axis=1),-1,1)))
  g=float(np.max(ang(actual[0][2][fi],actual[1][2][si])-ang(M[0][2][fi],M[1][2][si])))
  report.update(native_key_error_um=err*1e6,max_corner_normal_growth_deg=g)
  if err>1e-7 or g>config['max_seam_angle_growth_deg']:raise ValueError(report)
  return report
 except:
  for o,k in reversed(made):o.shape_key_remove(k)
  raise
 finally:w.scene=prev
