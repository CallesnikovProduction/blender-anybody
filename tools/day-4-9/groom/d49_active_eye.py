"""Fixed model-only opaque classification on the sole active native envelope."""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from d49_flow_hair import choose,ROLES
from d32_aperture_groom_probe import mesh
def native_inputs(s,p):
 choose(s);skin=[];eyes=[]
 for k in ROLES[:5]:
  if p+' | '+k in s.objects:skin.append(mesh(s.objects[p+' | '+k]))
 for side in 'RL':
  o=s.objects[p+' | Ocular outer envelope '+side];assert not o.hide_render and not o.hide_viewport
  v,t=mesh(o);d=o.data;d.calc_loop_triangles();assert set(d.polygons[j.polygon_index].material_index for j in d.loop_triangles)=={0,1}
  A=[]
  for field in ('EyeCoord','IrisRadius','PupilRadius','Anterior'):
   attr=d.attributes['D41_'+field];x=np.empty((len(v),3)if field=='EyeCoord'else len(v),np.float32);attr.data.foreach_get('vector'if field=='EyeCoord'else'value',x.ravel());A.append(x)
  eyes.append((side,v,t,A))
 return skin,eyes
def exported_inputs(skin_export,active_export):
 skin=[];eyes=[]
 for k in ROLES[:5]:
  x=active_export if k+'__P'in active_export else skin_export
  if k+'__P'in x:skin.append((x[k+'__P'],x[k+'__T']))
 for side in 'RL':
  k='Ocular outer envelope '+side;v=active_export[k+'__P'];t=active_export[k+'__T'];assert set(active_export[k+'__M'])=={0,1}
  A=[active_export[k+'__attr__D41_'+n].astype(np.float32)for n in ('EyeCoord','IrisRadius','PupilRadius','Anterior')]
  eyes.append((side,v,t,A))
 return skin,eyes
def active_context(inputs,grids):
 skin,eye=inputs;V=[];T=[];F=[]
 for v,t in skin:
  T.extend(t+len(V));V.extend(v);F.extend([None]*len(t))
 for side,v,t,A in eye:
  T.extend(t+len(V));V.extend(v);F.extend([(side,tuple(int(i)for i in tri),A)for tri in t])
 V=np.asarray(V);T=np.asarray(T);tree=BVHTree.FromPolygons(V,T,all_triangles=True);rows=[]
 for az,el,side,B,g,_,_ in grids:
  r,u,d=B.T;D=Vector(-d);front=float(np.max(V@d)+.05);base=Vector(d*front);lo=np.asarray(g['origin_xy']);H,W=g['ny'],g['nx'];step=g['step'];depth=np.full((H,W),-np.inf);m=np.zeros((H,W),np.int8)
  for j in range(H):
   row=base+Vector(u*(lo[1]+j*step))
   for i in range(W):
    h,_,ix,_=tree.ray_cast(row+Vector(r*(lo[0]+i*step)),D,1.)
    if h is None or F[ix] is None or F[ix][0]!=side:continue
    _s,tri,fields=F[ix];vv=V[T[ix]];a,b=vv[1]-vv[0],vv[2]-vv[0];p=np.asarray(h)-vv[0];aa=a@a;ab=a@b;bb=b@b;ap=a@p;bp=b@p;den=aa*bb-ab*ab
    if den<=1e-26:continue
    w1=(bb*ap-ab*bp)/den;w2=(aa*bp-ab*ap)/den;w=np.array([1-w1-w2,w1,w2]);Q,I,P,an=[w@x[list(tri)]for x in fields];rad=np.linalg.norm(Q);m[j,i]=3 if an>.5 and rad<=P+.00010 else (2 if an>.5 and rad<=I+.00010 else 1);depth[j,i]=np.asarray(h)@d
  rows.append((az,el,side,B,g,m,depth))
 return rows
