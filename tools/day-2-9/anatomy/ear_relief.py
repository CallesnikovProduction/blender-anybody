"""One bounded generic cartilage relief on existing optional closed D29 pinnae.
Does not change posterior attachment, 2D silhouette, previous contact faces, or head."""
import bpy,numpy as np,math
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from cranial_continuity import verts,triangles,smooth

def segment_dist(u,v,a,b):
 d=np.array(b)-a;P=np.column_stack((u,v))-a
 t=np.clip(P@d/(d@d),0,1);return np.linalg.norm(P-t[:,None]*d,axis=1)
def refine_pinna_relief(scene,prefix='D29'):
 if not scene.name.startswith('15 |'):raise ValueError('isolated scene 15 only')
 w=bpy.context.window;prior=w.scene;w.scene=scene;bpy.context.view_layer.update()
 head=scene.objects[f'{prefix} | Cranial vault and cervical support'];face=scene.objects[f'{prefix} | FaceFit and folded lid margins']
 h=[BVHTree.FromPolygons(verts(o,True),triangles(o),all_triangles=True) for o in (head,face)]
 result={}
 try:
  for side,sign in [('R',-1),('L',1)]:
   o=scene.objects[f'{prefix} | External pinna {side}'];V=verts(o);F=triangles(o)
   if len(V)!=3842 or set(o.users_scene)!={scene} or o.get('D29 relief adjustment'):raise ValueError('Unexpected or shared pinna')
   A=V[:1921];B=V[1921:];t=BVHTree.FromPolygons(V,F,all_triangles=True)
   old=set()
   for x in h:old|={i for i,j in t.overlap(x)}
   lock=np.zeros(len(V),bool)
   if old:lock[np.unique(F[sorted(old)])]=True
   r=np.concatenate(([0.],np.repeat(np.linspace(1/20,1,20),96)))
   angle=np.concatenate(([0.],np.tile(np.linspace(0,math.tau,96,endpoint=False),20)))
   u=r*np.cos(angle);v=r*np.sin(angle);P=.2*(V[:,2].max()-V[:,2].min())
   # A continuous inferior stem and the two limbs of the antihelix; distances in the generic 2D chart.
   a=np.column_stack([segment_dist(u,v,*z) for z in (((.13,-.35),(.18,.12)),((.18,.12),(.40,.60)),((.18,.12),(-.18,.55)))])
   crest=.17*P*np.exp(-(a.min(1)/.10)**2)
   bowl=-.13*P*np.exp(-((u+.12)/.32)**2-((v+.13)/.37)**2)
   # Interrupt anterior/inferior helix and distinguish tragus and small lower anti-tragus.
   interrupt=-.17*P*np.exp(-((r-.84)/.105)**2)*smooth(.18,.80,-u)*(1-smooth(.28,.75,v))
   lower=-.11*P*np.exp(-((r-.87)/.12)**2)*smooth(.46,.94,-v)
   tragus=.17*P*np.exp(-((u+.63)/.16)**2-((v+.07)/.18)**2)
   antitrag=.09*P*np.exp(-((u+.24)/.17)**2-((v+.52)/.17)**2)
   lobe=.06*P*np.exp(-((v+.77)/.21)**2-((u+.03)/.44)**2)
   z=(crest+bowl+interrupt+lower+tragus+antitrag+lobe)*(1-smooth(.83,1.,r))*(1-smooth(.64,.92,-u))
   z[lock[:1921]]=0.
   z[0]=0.;new=V.copy()
   desired=sign*A[:,0]+z
   # Protect posterior shell, true cartilage minimum thickness, and original 3D bounding extrema.
   desired=np.maximum(desired,sign*B[:,0]+P*.075)
   desired=np.minimum(desired,(sign*V[:,0]).max())
   new[:1921,0]=sign*desired;new[:1921][lock[:1921]]=V[:1921][lock[:1921]]
   assert np.array_equal(V[lock],new[lock])
   N=BVHTree.FromPolygons(new,F,all_triangles=True)
   if any(set(N.overlap(x))!=set(t.overlap(x)) for x in h):raise ValueError('Relief regression in attachment triangles')
   old_ext=V.min(0),V.max(0);new_ext=new.min(0),new.max(0)
   if max(np.linalg.norm(a-b) for a,b in zip(old_ext,new_ext))>.00015:raise ValueError('Ear bounds shifted')
   o.data=o.data.copy();inv=o.matrix_world.inverted()
   o.data.vertices.foreach_set('co',np.array([inv@Vector(a) for a in new],dtype=np.float32).ravel());o.data.update()
   o['D29 relief adjustment']='Generic cartilage variation; anchored attachment and bounds as before.'
   result[side]={'max_delta_m':float(np.linalg.norm(new-V,axis=1).max()),'locked':int(lock.sum()),'old_bounds_m':[a.tolist() for a in old_ext],'new_bounds_m':[a.tolist() for a in new_ext]}
  return result
 finally:w.scene=prior
