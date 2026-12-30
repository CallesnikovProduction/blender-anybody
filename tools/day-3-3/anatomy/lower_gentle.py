"""Reversible lower-third vertical contour study; no person-space measurements.
Upper native lip, mouth junction/corners, nasal base, E24, eyes, neck socket remain
fixed. Shared world field only below the native lower vermilion."""
import bpy,numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
from cranial_mass import FACE,SUPPORT,base,native,tree,smooth,validate
KEY='D33 | Lower-third jaw-chin gentle study'
def lower_field(p,c,kd):
 x,y,z=p.T;u=-z;a,b,d,e=c['depth_bands_m']
 # Integrate a C1 piecewise-linear slope: zero at departure, near-affine
 # compression on middle of band and zero at peak. This explicitly bounds
 # sagittal vertical shortening rather than concentrating it at midpoint.
 t=np.clip(u-a,0,b-a);h=float(c['ramp_shoulder_m']);L=b-a
 if not 0<h<L/2:raise ValueError('Invalid ramp shoulder')
 w=np.where(t<h,t*t/(2*h),np.where(t>L-h,L-h-(L-t)**2/(2*h),t-h/2))/(L-h)
 w*=1-smooth((u-d)/(e-d))
 a,b=c['anterior_y_band_m'];w*=1-smooth((y-a)/(b-a))
 a,b=c['socket_guard_m']
 if kd is not None:
  ds=np.array([kd.find(Vector(q))[2] for q in p]);w*=smooth((ds-a)/(b-a))
 v=np.zeros_like(p);v[:,2]=c['shorten_m']*w
 return v
def prepare_lower(scene,prefix,config):
 if bpy.context.window.scene!=scene:raise ValueError('Select requested scene')
 os=[scene.objects[prefix+' | '+n] for n in (FACE,SUPPORT)];B=[base(o) for o in os];M=[native(o) for o in os]
 group=os[1].vertex_groups.get('Socket_boundary_66')
 if group is None:raise ValueError('Missing neck socket interface')
 socket=[v.index for v in os[1].data.vertices if any(g.group==group.index and g.weight>0 for g in v.groups)]
 kd=KDTree(len(socket))
 for i,j in enumerate(socket):kd.insert(Vector(B[1][j]),i)
 kd.balance();G=[lower_field(p,config,kd) for p in B]
 group=os[1].vertex_groups.get('FaceRim_36_original_indices')
 si=np.array([v.index for v in os[1].data.vertices if any(g.group==group.index and g.weight>0 for g in v.groups)])
 dd=np.linalg.norm(B[1][si,None]-B[0][None,:],axis=2);fi=dd.argmin(1)
 if len(si)!=36 or len(set(fi))!=len(si) or dd.min(1).max()>config['seam_tol_m']:raise ValueError('Broken indexed native interface')
 delta=lower_field((B[0][fi]+B[1][si])*.5,config,kd);G[0][fi]=delta;G[1][si]=delta
 deps=[(o.name,native(o)[:2]) for o in scene.objects if o.type=='MESH' and o not in os and o.name.startswith(prefix+' | ')]
 plan=dict(objects=os,basis=B,native=M,field=G,seam=(fi,si),trees=[tree(*m[:2]) for m in M],static=[(n,tree(*v)) for n,v in deps])
 # Exact source native lip ring, mouth corners and nose are not deformed.
 lip=np.array([0,11,12,13,14,15,16,17,37,39,40,61,78,82,87,91,95,146,178,181,185,267,269,270,291,308,312,317,321,324,375,402,405,409,415])
 if np.any(G[0][lip]) or np.any(G[1][socket]):raise ValueError('Protected lip/socket moved')
 return plan,socket,lip
def validate_lower(plan,socket,lip,config):
 Q,r=validate(plan,config)
 P=[m[0] for m in plan['native']]
 r['mouth_anchors_exact']=bool(np.array_equal(Q[0][lip],P[0][lip]))
 r['neck_socket_exact']=bool(np.array_equal(Q[1][socket],P[1][socket]))
 r['chin_old_world_mm']=(P[0][np.argmin(P[0][:,2])]*1e3).tolist()
 r['chin_new_world_mm']=(Q[0][np.argmin(Q[0][:,2])]*1e3).tolist()
 return Q,r
def apply_lower_third(scene,prefix='D33',config=None):
 if config is None or not scene.name.startswith('19 |'):raise ValueError('Isolated Scene19 and native config required')
 w=bpy.context.window;prev=w.scene;w.scene=scene;bpy.context.view_layer.update();made=[]
 try:
  plan,socket,lip=prepare_lower(scene,prefix,config);Q,r=validate_lower(plan,socket,lip,config)
  if r['errors']:raise ValueError(r)
  for o in plan['objects']:
   if set(o.users_scene)!={scene} or o.data.users!=1 or (o.data.shape_keys and KEY in o.data.shape_keys.key_blocks):raise ValueError('Shared/already edited anatomy')
  for o,d in zip(plan['objects'],plan['field']):
   if not o.data.shape_keys:made.append((o,o.shape_key_add(name='Basis',from_mix=False)))
   key=o.data.shape_keys.key_blocks[0];P=np.array([v.co[:] for v in key.data],float);inv=np.array(o.matrix_world.inverted().to_3x3(),float)
   k=o.shape_key_add(name=KEY,from_mix=False);made.append((o,k));k.relative_key=key
   k.data.foreach_set('co',(P+d@inv.T).astype(np.float32).ravel());k.slider_min=0.;k.slider_max=1.;k.value=1.
  bpy.context.view_layer.update()
  from normal_repair import repair_lower_support_normals
  nr=repair_lower_support_normals(scene,plan,config);r['normal_fan_repair']=nr
  if nr.get('target_loop_error_deg',0)>.10 or nr.get('untouched_loop_normal_change_deg',0)>.10:raise ValueError(nr)
  actual=[native(o) for o in plan['objects']];err=max(float(np.linalg.norm(m[0]-q,axis=1).max()) for m,q in zip(actual,Q));fi,si=plan['seam'];M=plan['native']
  def ang(a,b):return np.degrees(np.arccos(np.clip(np.sum(a*b,axis=1),-1,1)))
  g=float(np.max(ang(actual[0][2][fi],actual[1][2][si])-ang(M[0][2][fi],M[1][2][si])))
  r.update(native_key_error_um=err*1e6,max_corner_normal_growth_deg=g)
  if err>1e-7 or g>config['max_seam_angle_growth_deg']:raise ValueError(r)
  return r
 except:
  for o,k in reversed(made):o.shape_key_remove(k)
  raise
 finally:w.scene=prev
