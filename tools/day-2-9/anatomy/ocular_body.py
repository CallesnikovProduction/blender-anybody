"""Peripheral annular iris-root closure against the native anterior scleral inner cup.
No per-person dimensions, no new opaque cap over the pupil, no exterior or shader edits."""
import bpy,numpy as np
from mathutils import Vector

def positions(o):return np.array([o.matrix_world@v.co for v in o.data.vertices],float)
def faces(o):return np.array([tuple(p.vertices) for p in o.data.polygons],int)
def unit(v):return v/np.linalg.norm(v,axis=-1,keepdims=True)
def hermite(p0,p1,t0,t1,t):
 return (2*t**3-3*t*t+1)*p0+(t**3-2*t*t+t)*t0+(-2*t**3+3*t*t)*p1+(t**3-t*t)*t1
def plan(scene,prefix):
 ans={}
 for s in 'RL':
  scl=scene.objects[f'{prefix} | Scleral volume {s}'];iri=scene.objects[f'{prefix} | Iris diaphragm {s}']
  I=positions(iri);C=positions(scl);F=faces(iri)
  if len(I)!=4096 or len(C)!=8962:raise ValueError('Expected the legacy live iris and the complete scleral interior/outer surface')
  N=128;M=16;r=11 # Retain the complete working diaphragm and existing bore to this ring.
  A=I[:M*N].reshape(M,N,3);B=I[M*N:].reshape(M,N,3)[::-1].copy()
  S=C[1:-1].reshape(-1,N,3)
  # Interior scleral shell reaches the transitional collar at 28, outer shell starts at 30.
  # The attachment is NOT cut out of the wall; seat the full iris root into the existing continuous shell.
  # Circumferential seat at the deep side of the native closure ring; front / rear bands use a small radial substrate overlap.
  joint=S[26].copy();rad=unit((S[25]-S[27])[:,[0,2]])
  n=np.zeros_like(joint);n[:,[0,2]]=rad
  # First root point follows native internal wall; extend into its annular supporting tissue by a fraction of original iris thickness.
  th=np.median(np.linalg.norm(A[r]-B[r],axis=1))
  end_front=joint+n*(th*.48)
  end_back=end_front+np.array([0.,th,0.])
  # Match first derivative at the existing visible outer iris toward a circumferential contact support.
  fdx=end_front-A[r];bdx=end_back-B[r]
  u0=unit(A[r]-A[r-1]);v0=unit(B[r]-B[r-1])
  # Endpoint tangent follows the open cavity toward its peripheral supporting tissue, not a free-floating disk.
  u1=unit(S[25]-S[27])
  fd=np.linalg.norm(fdx,axis=1)[:,None];bd=np.linalg.norm(bdx,axis=1)[:,None]
  Q=A.copy();T=B.copy()
  for j in range(r+1,M):
   t=(j-r)/(M-1-r)
   Q[j]=hermite(A[r],end_front,u0*fd*.64,u1*fd*.50,t)
   T[j]=hermite(B[r],end_back,v0*bd*.64,u1*bd*.50,t)
  assert np.array_equal(Q[:r+1],A[:r+1]) and np.array_equal(T[:r+1],B[:r+1])
  D=np.concatenate((Q.reshape(-1,3),T[::-1].reshape(-1,3)))
  ix=np.arange(len(I));mask=np.zeros(len(I),bool);mask[(r+1)*N:M*N]=True;mask[M*N:(2*M-r-1)*N]=True
  assert np.array_equal(D[~mask],I[~mask])
  # A separate root/ciliary region label and optional neutral material slot are a controlled experiment.
  lab=np.any(mask[F],axis=1).astype(np.int32)
  ans[s]={'obj':iri,'sclera':scl,'source':I,'new':D,'faces':F,'label':lab,'mask':mask,'root_front':end_front,'root_back':end_back}
 return ans
def apply_ocular_body(scene,prefix='D29'):
 if not scene.name.startswith('15 |'):raise ValueError('Expected a separately isolated Scene 15')
 w=bpy.context.window;previous=w.scene;w.scene=scene
 try:
  q=plan(scene,prefix);result={}
  for s,j in q.items():
   ob=j['obj']
   if set(ob.users_scene)!={scene} or ob.data.shape_keys is not None or ob.data.attributes.get('D29_IrisBoundary'):raise ValueError('Refuse shared or duplicate edits')
  for s,j in q.items():
   ob=j['obj'];slots=[(v.link,v.material) for v in ob.material_slots];ob.data=ob.data.copy()
   for slot,(link,material) in zip(ob.material_slots,slots):slot.link=link;slot.material=material
   inv=ob.matrix_world.inverted();V=np.array([inv@Vector(v) for v in j['new']],dtype='f')
   ob.data.vertices.foreach_set('co',V.reshape(-1));ob.data.update()
   ob.data.materials.append(j['sclera'].material_slots[0].material)
   slot=ob.material_slots[-1];slot.link='OBJECT';slot.material=j['sclera'].material_slots[0].material
   a=ob.data.attributes.new('D29_IrisBoundary','INT','FACE');a.data.foreach_set('value',j['label'])
   ob.data.polygons.foreach_set('material_index',j['label'])
   g=ob.vertex_groups.new(name='D29 • circumferential iris root');g.add(np.where(j['mask'])[0].tolist(),1.,'REPLACE')
   ob['D29 ocular body']='Whole annular attachment of diaphragm to existing scleral inner cup, not a free opaque slab.'
   result[s]={'edited_vertices':int(j['mask'].sum()),'root_polygons':int(j['label'].sum()),'max_delta_m':float(np.linalg.norm(j['new']-j['source'],axis=1).max()),
        'opaque_roles':{'0':'inherited visible iris diaphragm','1':'root transition tissue (new material slot, neutral inherited sclera for diagnostic)'}}
  return result
 finally:w.scene=previous
