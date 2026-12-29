"""One posterior-superior cranial redistribution, native topology and exact visible anchors unchanged.
All scales derive from the existing model, not images or personal measurements."""
import bpy, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from cranial_continuity import verts,triangles,indices

def smooth(a,b,x):
 t=np.clip((x-a)/(b-a),0,1);return t*t*t*(10+t*(-15+6*t))
def plan(scene,prefix='D29'):
 o=scene.objects[f'{prefix} | Cranial vault and cervical support']
 V=verts(o);F=triangles(o)
 ir=[scene.objects[f'{prefix} | Iris diaphragm {s}'] for s in 'RL'];cen=np.array([verts(q)[:128].mean(0) for q in ir])
 E=cen[:,2].mean();IPD=float(np.linalg.norm(cen[0]-cen[1]))
 seam=np.array(indices(o,'FaceRim_36_original_indices'));socket=np.array(indices(o,'Socket_boundary_66'))
 if len(seam)!=36 or len(socket)!=66:raise ValueError('Unexpected cranial support topology')
 Yf=float(V[seam,1].max())
 Yp=float(V[V[:,2]>E-.45*IPD,1].max());L=Yp-Yf
 # Posterior mass starts behind anterior temple seam, and fades to existing lower occiput.
 Y0=Yf+.09*L;Y1=Yf+.58*L;Y2=Yp-.21*L;Y3=Yp-.015*L
 Z0=E-.105*IPD;Z1=E+.46*IPD
 X0=float(V[seam,0].min()+V[seam,0].max())*.5
 H=float(np.ptp(V[seam,0])*.5)
 amp=.151*L
 def field(P):
  x,y,z=np.asarray(P).T
  wy=smooth(Y0,Y1,y)*(1-smooth(Y2,Y3,y))
  wz=smooth(Z0,Z1,z)
  wx=1-.16*smooth(.22,.93,np.abs(x-X0)/H)
  return amp*wy*wz*wx
 d=field(V);N=V.copy();N[:,2]+=d
 assert max(abs(d[seam]))==0. and max(abs(d[socket]))==0.
 assert max(abs(d[V[:,2]<Z0]))==0.
 return dict(o=o,old=V,new=N,faces=F,delta=d,field=field,
             parameters={'span_m':L,'max_possible_lift_m':amp,'posterior_y_transition_m':[Y0,Y1,Y2,Y3],'above_anchor_z_m':[Z0,Z1],'lateral_radius_m':H},seam=seam,socket=socket)
def apply_posterior_vault(scene,prefix='D29'):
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
