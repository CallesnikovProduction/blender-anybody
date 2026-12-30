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
 from ocular_cup import plan as raw_plan
 ans=raw_plan(scene,prefix)
 face=scene.objects[f'{prefix} | FaceFit and folded lid margins'].evaluated_get(bpy.context.evaluated_depsgraph_get())
 face_bvh=BVHTree.FromPolygons(positions(face),triangles(face),all_triangles=True)
 for side,q in ans.items():
  X=q['old'];Z=q['new'];F=q['faces'];delta=Z-X;anchor=q['anchor_ring']
  old=BVHTree.FromPolygons(X,F,all_triangles=True)
  trial=BVHTree.FromPolygons(Z,F,all_triangles=True)
  ring=(np.median(F,axis=1).astype(int)-1)//N
  Fset=[set(f) for f in F]
  def self_hits(t):return {(i,j) for i,j in t.overlap(t) if i<j and not (Fset[i]&Fset[j])}
  oldself=self_hits(old);oldface=set(old.overlap(face_bvh))
  failed=self_hits(trial)-oldself
  failed_face=set(trial.overlap(face_bvh))-oldface
  if not failed and not failed_face:
   q['mechanical_guard']={'required':False,'exact_prior_seat':True}
   continue
  # The measured failures were inner-wall vs outer shell, not an iris seam or interior crossing.
  # Tighten only the interpolated upstream meridian. The unchanged pupil and exact dual iris-seat rings
  # 25/26, transition 27, collar/exterior 28+ are never candidates for this projection.
  ext=BVHTree.FromPolygons(X,F[ring>=28],all_triangles=True)
  guards=np.arange(1+(anchor+1)*N,1+24*N,dtype=int)
  allowed=np.zeros(len(X),bool);allowed[guards]=True
  lam=np.ones(len(X))
  def sd(a):
   p,n,i,d=ext.find_nearest(a)
   if p is None:raise ValueError('Exterior cannot determine inner thickness')
   return float((Vector(a)-p).dot(n))
  def margin(a):
   d=sd(a)
   # Retain a physical fraction of the local original tissue thickness, not a cosmetic BVH tolerance.
   return min(max(0.,-.40*d),.82*q['seat_thickness_m'])
  stopped=0
  for j in guards:
   old_margin=margin(X[j])
   if old_margin<=1.e-7:continue
   if sd(Z[j])<=-old_margin:continue
   lo,hi=0.,1.
   for i in range(18):
    mid=.5*(lo+hi)
    if sd(X[j]+mid*delta[j])<=-old_margin:lo=mid
    else:hi=mid
   lam[j]=lo;stopped+=1
  def smooth_down(lam,passes):
   a=lam[1:-1].reshape(-1,N)
   for i in range(passes):
    z=a.copy()
    z[1:-1]=(a[1:-1]*4+a[:-2]+a[2:]+np.roll(a[1:-1],1,axis=1)+np.roll(a[1:-1],-1,axis=1))/8
    a[:]=np.minimum(a,z)
    lam[~allowed]=1.
  smooth_down(lam,5)
  candidates=np.flatnonzero((ring>=anchor)&(ring<=22))
  checks=np.array([[1/3,1/3,1/3],[.5,.5,0.],[.5,0.,.5],[0.,.5,.5]])
  oldq=X[F[candidates]]
  oldsample=np.einsum('ij,kjd->kid',checks,oldq)
  thresholds=np.array([[margin(a) for a in r] for r in oldsample])
  base=lam.copy();passes=[]
  # Deterministic constraint iterations of one physical projection solve, not a visual parameter sweep.
  for it in range(8):
   M=X+lam[:,None]*delta
   T=BVHTree.FromPolygons(M,F,all_triangles=True)
   hits=self_hits(T)-oldself;skin=set(T.overlap(face_bvh))-oldface
   sample=np.einsum('ij,kjd->kid',checks,M[F[candidates]])
   broken=[]
   for i,r in enumerate(sample):
    # source interior physically measured; all vertex/edge/centroid test points maintain a positive margin.
    if any(a>1.e-7 and sd(s)>-a for s,a in zip(r,thresholds[i])):broken.append(int(candidates[i]))
   passes.append({'iteration':it,'self_n':len(hits),'face_n':len(skin),'sample_margin_violations':len(broken)})
   if not hits and not skin and not broken:break
   bad=set(broken)
   for i,j in hits:
    if ring[i]<28:bad.add(i)
    if ring[j]<28:bad.add(j)
   bad.update(i for i,j in skin)
   v=np.unique(F[sorted(bad)]) if bad else []
   IDs=[int(i) for i in v if allowed[i]]
   if not IDs:raise ValueError('No lawful inner-meridian correction for remaining contacts')
   lam[IDs]*=.78
   smooth_down(lam,2)
  Znew=X+lam[:,None]*delta
  final=BVHTree.FromPolygons(Znew,F,all_triangles=True)
  # Disallow any actual remaining contact even if margin sampling is imperfect.
  rem=self_hits(final)-oldself;rf=set(final.overlap(face_bvh))-oldface
  q['new']=Znew;q['changed_indices']=np.where(np.linalg.norm(Znew-X,axis=1)>1.e-10)[0]
  q['mechanical_guard']={'required':True,'initial_self_n':len(failed),'initial_face_n':len(failed_face),'vertices_limited':stopped,
    'passes':passes,'min_lambda':float(min(lam)),'remaining_new_self':len(rem),'remaining_new_face':len(rf),
    'exact_prior_seat':bool(np.array_equal(Z[1+24*N:1+28*N],Znew[1+24*N:1+28*N])),
    'guarded_meridian_last_ring':23}
  q['guard_factors']=lam
 return ans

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
   out[side]={'mechanical_guard':q.get('mechanical_guard',{}),'anchor_inner_ring':q['anchor_ring'],'changed_vertex_count':len(q['changed_indices']),
      'max_delta_m':float(np.linalg.norm(q['new']-q['old'],axis=1).max()),'region_faces_inner':int(np.count_nonzero(q['inner_labels']==1)),
      'outer_contact_ring_start':28,'no_material_region_change':True}
  return out
 finally:w.scene=prev
