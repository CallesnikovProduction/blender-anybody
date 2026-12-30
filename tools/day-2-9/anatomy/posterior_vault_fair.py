"""One posterior-superior cranial redistribution, native topology and exact visible anchors unchanged.
All scales derive from the existing model, not images or personal measurements."""
import bpy, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from cranial_continuity import verts,triangles,indices

def smooth(a,b,x):
 t=np.clip((x-a)/(b-a),0,1);return t*t*t*(10+t*(-15+6*t))
def plan(scene,prefix='D29'):
 import posterior_vault as source
 prior=source.plan(scene,prefix)
 o=prior['o'];V=prior['old'];P=prior['new'];F=prior['faces'];old_field=prior['field']
 args=prior['parameters'];L=args['span_m'];amp=float(prior['delta'].max())
 E=np.array([e.vertices[:] for e in o.data.edges],int)
 # Actual orthographic upper silhouette over all X, with no private/photographic measurements.
 def outline(v,ys):
  z=[]
  A=v[E[:,0]];B=v[E[:,1]];a=A[:,1];b=B[:,1]
  for y in ys:
   m=((a<=y)&(b>y))|((b<=y)&(a>y))
   t=(y-a[m])/(b[m]-a[m]);q=A[m,2]+t*(B[m,2]-A[m,2])
   z.append(float(q.max()))
  return np.array(z)
 peak=V[np.argmax(V[:,2])]
 y0=float(peak[1]);y1=float(args['posterior_y_transition_m'][-1])
 ys=np.linspace(y0,y1,161);z0=outline(V,ys);zP=outline(P,ys)
 # Upper concave hull, monotonic slopes by construction.
 hull=[]
 for i in range(len(ys)):
  while len(hull)>=2:
   a,b=hull[-2:]
   if (zP[b]-zP[a])/(ys[b]-ys[a])+1e-11 >= (zP[i]-zP[b])/(ys[i]-ys[b]):break
   hull.pop()
  hull.append(i)
 conc=np.interp(ys,ys[hull],zP[hull])
 # Symmetric concavity-preserving filter (positive kernel), with linear extrapolation at ends.
 dy=ys[1]-ys[0];sigma=L*.030/dy
 rad=int(np.ceil(3*sigma));k=np.arange(-rad,rad+1);G=np.exp(-.5*(k/sigma)**2);G/=G.sum()
 left=conc[0]+np.arange(-rad,0)*(conc[1]-conc[0]);right=conc[-1]+np.arange(1,rad+1)*(conc[-1]-conc[-2])
 fair=np.convolve(np.concatenate((left,conc,right)),G,mode='valid')
 # Keep the superior pole and rear transition. Added lift only spreads the existing prior.
 correction=fair-zP
 correction*=smooth(y0,y0+.10*L,ys)*(1-smooth(y1-.11*L,y1,ys))
 slopes=np.gradient(correction,ys)
 Z0,Z1=args['above_anchor_z_m'];X0=float(np.mean([V[prior['seam'],0].min(),V[prior['seam'],0].max()]));H=args['lateral_radius_m']
 def herm(P,x,y,m):
  ii=np.clip(np.searchsorted(x,P,side='right')-1,0,len(x)-2)
  a=x[ii];b=x[ii+1];t=np.clip((P-a)/(b-a),0,1)
  h=(2*t**3-3*t*t+1)*y[ii]+(t**3-2*t*t+t)*m[ii]*(b-a)+(-2*t**3+3*t*t)*y[ii+1]+(t**3-t*t)*m[ii+1]*(b-a)
  return np.where((P<x[0])|(P>x[-1]),0.,h)
 # Lock seam and the previous actual closed ear attachments, not a person-specific mark.
 old=BVHTree.FromPolygons(V,F,all_triangles=True)
 protected=set(prior['seam'].tolist())|set(prior['socket'].tolist())
 for side in 'RL':
  ear=scene.objects.get(f'{prefix} | External pinna {side}')
  if ear:
   tr=BVHTree.FromPolygons(verts(ear),triangles(ear),all_triangles=True)
   for x,z in old.overlap(tr):protected.update(F[x].tolist())
 lock=np.array(sorted(protected));A=V[lock]
 def field_unscaled(P):
  x,y,z=np.asarray(P).T
  c=herm(y,ys,correction,slopes)
  wz=smooth(Z0,Z1,z)
  wx=1-.16*smooth(.22,.93,np.abs(x-X0)/H)
  top=np.interp(y,ys,z0);wt=np.maximum(smooth(Z0,Z1,top),.35)
  # Soft distance-weighted lock extends a zero-derivative boundary around the exact root/seam.
  ds=np.linalg.norm(np.asarray(P)[:,None,:]-A[None,:,:],axis=2).min(1)
  safe=smooth(.012*L,.11*L,ds)
  return np.maximum(0.,old_field(P)+c*wz*wx*safe/wt)
 uns=field_unscaled(V);scale=min(1.,amp/max(1e-12,uns.max()))
 def field(P):return field_unscaled(P)*scale
 d=field(V);N=V.copy();N[:,2]+=d
 assert np.array_equal(V[lock],N[lock])
 assert N[:,2].max()<=V[:,2].max()+1.e-5
 prior['new']=N;prior['delta']=d;prior['field']=field
 prior['parameters']=dict(args,method='concave silhouette majorant of previous posterior field; positive kernel slope fairing; exact seam/root/neck locks',kernel_sigma_m=L*.030,max_previous_delta_m=amp,fairing_scale=scale,
   original_silhouette_samples_m=[[float(a),float(b)] for a,b in zip(ys,zP)],target_fair_profile_samples_m=[[float(a),float(b)] for a,b in zip(ys,fair)])
 return prior

def apply_posterior_vault_fair(scene,prefix='D29'):
 if not scene.name.startswith('15 |'):raise ValueError('Isolate on scene 15')
 win=bpy.context.window;previous=win.scene;win.scene=scene;bpy.context.view_layer.update()
 try:
  u=plan(scene,prefix);o=u['o'];V=u['old'];N=u['new'];F=u['faces'];d=u['delta']
  if set(o.users_scene)!={scene} or o.data.shape_keys is not None or o.get('D29 posterior fairing'):raise ValueError('Shared/edited vault')
  old=BVHTree.FromPolygons(V,F,all_triangles=True);new=BVHTree.FromPolygons(N,F,all_triangles=True)
  # Pinning is checked against actual attachment face pairs, with no arbitrary external widening.
  for side in 'RL':
   ear=scene.objects.get(f'{prefix} | External pinna {side}')
   if ear:
    b=BVHTree.FromPolygons(verts(ear),triangles(ear),all_triangles=True)
    a=set(old.overlap(b));c=set(new.overlap(b))
    if a!=c:raise ValueError('Pinna attachment pairs changed')
    if a:
     h=np.unique(F[[i for i,j in a]]);assert np.array_equal(V[h],N[h])
  # Existing skin material and all UV/Color/group IDs preserved; differential normal update
  # rather than keeping obsolete previous split normals across moved surfaces.
  norm=np.array([x.vector for x in o.data.corner_normals],dtype=float)
  loop=np.array([p.vertex_index for p in o.data.loops],int)
  inv=o.matrix_world.inverted();M=np.asarray(o.matrix_world.to_3x3(),float);Mi=np.linalg.inv(M)
  if not np.allclose(M,np.eye(3),atol=1e-7):raise ValueError('Expected applied metric transform')
  P=V.copy();h=u['parameters']['span_m']*.0003
  grad=[]
  for a in range(3):
   b=np.zeros(3);b[a]=h;grad.append((u['field'](P+b)-u['field'](P-b))/(2*h))
  G=np.asarray(grad).T;den=1.+G[:,2];assert den.min()>.40
  Q=norm.copy();g=G[loop];z=norm[:,2]/den[loop]
  Q[:,0]-=g[:,0]*z;Q[:,1]-=g[:,1]*z;Q[:,2]=z
  ids=np.linalg.norm(g,axis=1)>1e-9;Q[ids]/=np.linalg.norm(Q[ids],axis=1)[:,None]
  slots=[(s.link,s.material) for s in o.material_slots];o.data=o.data.copy()
  for i,(link,material) in enumerate(slots):o.material_slots[i].link=link;o.material_slots[i].material=material
  o.data.vertices.foreach_set('co',np.array([inv@Vector(x) for x in N],dtype=np.float32).ravel());o.data.update()
  o.data.normals_split_custom_set(Q.tolist())
  group=o.vertex_groups.new(name='D29 posterior-superior vault • supported')
  for i,x in enumerate(d):
   if x>1e-8:group.add([i],float(x/d.max()),'REPLACE')
  o['D29 posterior fairing']='Generic posterior height redistribution, not inferred individual skull.'
  return {'params':u['parameters'],'changed_vertex_ids':np.where(d>1e-8)[0].tolist(),
   'displacement_world_m':[[int(k),0.,0.,float(x)] for k,x in enumerate(d) if x>1e-8],
   'max_delta_m':float(d.max()),'preserved_seam_indices':u['seam'].tolist(),'preserved_socket_indices':u['socket'].tolist(),
   'native_normal_map_jacobian_min':float(den.min()),'native_normal_map_jacobian_max':float(den.max())}
 finally:win.scene=previous
