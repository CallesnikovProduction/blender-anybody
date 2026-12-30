"""Bounded brow-volume study from editable existing native scalp-free brow roots.
Keep lash/scalp arrays, original materials, eye and skin exact. Reproject only
broadened brow roots on actual surface; actual 9-point clearance via D33 helper.
No external source coordinates and no count inflation. Private config explicit.
"""
from __future__ import annotations
import bpy,numpy as np,json,hashlib,math
from pathlib import Path
from mathutils import Vector
from d33_facial_groom import Surface,eye_names,brow_path,physical,replace

def sha(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def smooth(x):x=np.clip(x,0.,1.);return x*x*(3-2*x)
def stats(x):return dict(zip(('min','p05','p50','p95','max'),map(float,np.quantile(x,[0,.05,.5,.95,1]))))
def read(o):
 d=o.data;N=np.asarray([len(c.points)for c in d.curves],dtype='<i4');assert np.all(N==N[0]);P=np.empty((len(d.points),3),dtype='<f4');R=np.empty(len(P),dtype='<f4');d.attributes['position'].data.foreach_get('vector',P.ravel());d.attributes['radius'].data.foreach_get('value',R)
 return P.reshape(-1,N[0],3),R.reshape(-1,N[0]),N

def apply_brow_style(scene,prefix,config):
 if not scene.name.startswith('20 |'):raise ValueError('Only isolated Scene20 authorized')
 cfg=json.loads(Path(config).read_text())if isinstance(config,(str,Path))else dict(config);bpy.context.window.scene=scene
 if 'Daylight | dressed study' in scene.view_layers:bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study']
 bpy.context.view_layer.update();get=lambda n:scene.objects[prefix+' | '+n];o=get('Brows • strand groom');assert len(o.users_scene)==1 and o.data.users==1 and len(o.data.materials)==1
 face=Surface([get('FaceFit and folded lid margins')]);eyes=Surface([scene.objects[n]for s in 'RL'for n in eye_names(prefix,s)]);P,R,N=read(o);old=P.copy();d=o.data;t=np.empty(len(P),dtype='<f4');side=np.empty(len(P),dtype='<i4');d.attributes['d33_along'].data.foreach_get('value',t);d.attributes['d33_side'].data.foreach_get('value',side)
 # Keep prior model-specific horizontal span/arch center. Broaden the body
 # based on existing native root scatter, not a projected photo-width value.
 target_z=P[:,0,2].astype(float);widths={};newP=[];newR=[];attach=[];meta=[];reject=[];margins=[];optic=[]
 cfg_safe=float(cfg['radius_safety_mm'])*.001
 for si in (0,1):
  ids=np.flatnonzero(side==si);z=P[ids,0,2];t0=t[ids];x=P[ids,0,0];span=np.ptp(x);bins=np.linspace(.025,.975,20);cent=[];valid=[]
  for b in bins:
   mask=abs(t0-b)<.055
   if mask.sum()>6:cent.append(np.median(z[mask]));valid.append(b)
  center=np.interp(t0,valid,cent);body=smooth((t0-.04)/.21)*(1-smooth((t0-.61)/.36));medial=smooth(t0/.12)*(1-smooth((t0-.18)/.21));stretch=1+cfg['body_width_gain']*body+cfg['medial_width_gain']*medial
  arch=cfg['arch_raise_fraction']*span*np.exp(-((t0-.57)/.25)**2);za=center+(z-center)*stretch+arch;target_z[ids]=za
  widths[str(si)]={'old_model_root_spread_mm':stats((z-center)*1000),'new_proposed_spread_mm':stats((za-center-arch)*1000),'arch_shift_mm':stats(arch*1000)}
 for i in range(len(P)):
  sign=1 if side[i] else -1;x,z=float(P[i,0,0]),float(target_z[i]);q=P[i,-1]-P[i,0];length=max(.0015,math.hypot(q[0],q[2]));angle=math.atan2(q[2]+.10*length,sign*q[0]);body=smooth((t[i]-.07)/.23)*(1-smooth((t[i]-.64)/.31));length*=1+cfg['body_length_gain']*body;angle=max(-.68,min(1.38,angle+.09*body));rad=float(R[i,0]);loft=float(cfg['loft_mm'])*.001*(.92+.08*math.sin(12*t[i]));hit=face.ray(x,z);art=None
  if hit is not None:art,issue=brow_path(face,eyes,hit,x,z,sign,length,angle,rad,cfg_safe,loft,n=int(N[i]))
  if art is None:
   # One bounded compromise in actual shape, no silent lost fibers.
   z=.45*z+.55*float(P[i,0,2]);hit=face.ray(x,z)
   if hit is not None:art,issue=brow_path(face,eyes,hit,x,z,sign,length*.92,angle,rad,cfg_safe,loft+.000045,n=int(N[i]))
  if art is None:reject.append(i);continue
  pp,rr,A,sm,em=art;newP.append(pp);newR.append(rr);attach.append(A);meta.append((int(side[i]),3,-1,float(t[i])));margins.append(sm*1000);optic.append(em*1000)
 if reject:raise RuntimeError('No count loss permitted; unresolved brow fibers '+str(reject[:30]))
 # Existing native brow material is reused unchanged, isolate shape not tint.
 rec=replace(o,newP,newR,attach,meta,d.materials[0],list(face.components.values())[0]);rec.update({'decision':'PASS_9_POINT_GENERATION','old_position_sha256':sha(P),'old_curve_count':len(old),'min_distal_skin_margin_mm':min(margins),'min_optic_margin_mm':min(optic),'root_width_diagnostic':widths,'method':'Model-native root section widening, gently rounded arch, preserved count/material and unaffected lash/scalp. Actual face-ray root regeneration plus 9-point skin/eye segment checks.'});return rec
