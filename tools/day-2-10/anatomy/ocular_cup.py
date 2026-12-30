"""D210 anterior scleral inner-cup reconstruction, one continuous native opaque body.
The exterior sclera, actual contact collar, iris, pupil, optical shell and gaze remain native.
No added mask, material region assignments or person-specific measured constants."""
import bpy, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

N=128
def positions(o):return np.array([o.matrix_world@v.co for v in o.data.vertices],float)
def triangles(o):return np.array([tuple(p.vertices) for p in o.data.polygons],int)
def shape_monotone(a,b,m0,m1,t):
 # Componentwise limited Hermite segment. The native inner cup is not replaced with a sphere or removed.
 d=b-a
 nz=np.abs(d)>1.e-12
 u=np.divide(m0,d,out=np.zeros_like(d),where=nz)
 v=np.divide(m1,d,out=np.zeros_like(d),where=nz)
 u=np.maximum(u,0);v=np.maximum(v,0)
 scale=np.minimum(1.,3/np.maximum(1.e-12,np.sqrt(u*u+v*v)))
 m0=u*scale*d;m1=v*scale*d
 return (2*t**3-3*t*t+1)*a+(t**3-2*t*t+t)*m0+(-2*t**3+3*t*t)*b+(t**3-t*t)*m1

def plan(scene,prefix='D210'):
 result={}
 for side in 'RL':
  sc=scene.objects[f'{prefix} | Scleral volume {side}'];ir=scene.objects[f'{prefix} | Iris diaphragm {side}'];co=scene.objects[f'{prefix} | Corneal shell {side}']
  X=positions(sc);I=positions(ir);C=positions(co);F=triangles(sc)
  if len(X)!=8962 or len(I)!=4096 or len(C)!=7042 or np.any([len(p.vertices)!=3 for p in sc.data.polygons]):raise ValueError('Unexpected source structure')
  S=X[1:-1].reshape(-1,N,3);J=I.reshape(32,N,3)
  front=J[15];rear=J[16];center=front[:,[0,2]].mean(0)
  u=front[:,[0,2]]-center;u/=np.linalg.norm(u,axis=1)[:,None]
  normal=np.zeros_like(front);normal[:,[0,2]]=u
  thickness=float(np.median(np.linalg.norm(front-rear,axis=1)))
  # Paired anterior/posterior seating chart surrounds the complete *existing* iris root.
  # The scleral material occupies the exterior side of this wall, so both iris edge rings seat within true tissue.
  posterior=rear-normal*(.48*thickness);posterior[:,1]+=thickness*.30
  anterior=front-normal*(.48*thickness);anterior[:,1]-=thickness*.16
  # Maximum native whole-ring tangent anchor strictly behind the desired posterior chamber wall.
  valid=[j for j in range(4,22) if np.min(S[j,:,1]-posterior[:,1])>=5*thickness]
  if not valid:raise ValueError('No supported whole-cup anchor')
  k=valid[-1];Q=S.copy();span=25-k
  m0=(S[k]-S[k-1])*span;m1=(anterior-posterior)*span*.78
  for j in range(k+1,26):
   Q[j]=shape_monotone(S[k],posterior,m0,m1,(j-k)/span)
  Q[25]=posterior;Q[26]=anterior
  # Single rounded terminal curve to exact native inner corneal collar, not a free plate.
  Q[27]=shape_monotone(anterior,S[28],(anterior-posterior)*1.25,(S[28]-S[27])*1.35,.5)
  Z=X.copy();Z[1:-1]=Q.reshape(-1,3)
  assert np.array_equal(X[1+28*N:],Z[1+28*N:])
  assert np.array_equal(X[:1+(k+1)*N],Z[:1+(k+1)*N])
  # Independent FACE diagnostic labels only: 0 existing outer/collar; 1 newly connected inner path; 2 posterior retained.
  ring=((np.median(F,axis=1).astype(int)-1)//N)
  lab=np.where(ring<k,2,np.where(ring<28,1,0)).astype(np.int32)
  result[side]={'obj':sc,'iris':ir,'cornea':co,'old':X,'new':Z,'faces':F,'inner_labels':lab,
     'anchor_ring':k,'seat_thickness_m':thickness,'changed_indices':np.where(np.linalg.norm(Z-X,axis=1)>1e-10)[0]}
 return result

def apply_ocular_cup(scene,prefix='D210'):
 if not scene.name.startswith('16 |'):raise ValueError('Isolate an editable Scene16 copy')
 w=bpy.context.window;prev=w.scene;w.scene=scene;bpy.context.view_layer.update()
 try:
  ans=plan(scene,prefix);out={}
  for side,q in ans.items():
   o=q['obj']
   if set(o.users_scene)!={scene} or o.data.shape_keys or o.data.attributes.get('D210_ScleralRegion'):raise ValueError('Original/shared/duplicate globe edit refused')
  for side,q in ans.items():
   o=q['obj'];slots=[(x.link,x.material) for x in o.material_slots]
   o.data=o.data.copy()
   for i,(link,mat) in enumerate(slots):o.material_slots[i].link=link;o.material_slots[i].material=mat
   inv=o.matrix_world.inverted();P=np.array([inv@Vector(v) for v in q['new']],np.float32)
   o.data.vertices.foreach_set('co',P.ravel());o.data.update()
   a=o.data.attributes.new('D210_ScleralRegion','INT','FACE');a.data.foreach_set('value',q['inner_labels'])
   g=o.vertex_groups.new(name='D210 anterior inner cup • native connection');g.add(q['changed_indices'].tolist(),1.,'REPLACE')
   o['D210 chamber']='Same closed opaque body; native exterior/contact collar and real iris retained. Continuous reparameterized scleral inner chamber.'
   out[side]={'anchor_inner_ring':q['anchor_ring'],'changed_vertex_count':len(q['changed_indices']),
      'max_delta_m':float(np.linalg.norm(q['new']-q['old'],axis=1).max()),'region_faces_inner':int(np.count_nonzero(q['inner_labels']==1)),
      'outer_contact_ring_start':28,'no_material_region_change':True}
  return out
 finally:w.scene=prev
