"""Root-preserving, native grouped lash restyle. Generic static model-space operation."""
from __future__ import annotations
import numpy as np,bpy,math,json,hashlib,sys
from pathlib import Path
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[2]
for role in ('day-3-3/groom','day-3-4/groom','day-3-9/groom'):sys.path.insert(0,str(ROOT/role))
from d39_brow_infill import _read,_guard
from d39_lash_transport import _surfaces,_probe,_pair_report,_pass
def sha(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()
def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def cfg_dict(x):return json.loads(Path(x).read_text())if isinstance(x,(str,Path))else dict(x)
def apply_lash_style(scene,prefix,config):
 cfg=cfg_dict(config);F,S,E=_surfaces(scene,prefix);o=scene.objects[prefix+' | Lashes • strand groom'];d=o.data
 assert o.type=='CURVES' and len(o.users_scene)==1 and d.users==1 and not o.modifiers and not o.animation_data and len(d.materials)==1
 P,R,N,A=_read(o);t=A['d33_along'][:,0];side=A['d33_side'][:,0];reg=A['d33_region'][:,0];group=A['d33_group'][:,0]
 K=P.shape[1];assert K>=12;assert set(reg)=={1,2}
 u=np.clip((np.arange(K)-2)/(K-3),0,1);v=smooth(u);f=np.sin(np.pi*u)**1.25
 q=P.astype(float);r=R.astype(float);sg=np.sign(P[:,0,0]);upper=reg==1;outer=smooth((t-.37)/.54)
 for si in (0,1):
  for band in (1,2):
   for g in np.unique(group[(side==si)&(reg==band)]):
    I=np.flatnonzero((side==si)&(reg==band)&(group==g));core=I[np.argmax(R[I,0])];tip=P[I,-1,:].mean(0)
    q[I]+=cfg['gather']*(tip[None,None,:]-P[I,-1,None,:])*v[None,:,None]**1.40
    ex=sg[I]
    if band==1:
     x=cfg['upper_outer_mm']*.001*(.12+.88*outer[I])*(.90+.10*np.sin(g*1.94+.5))
     z=.001*cfg['upper_lift_mm']*(.20+.80*np.sin(np.pi*t[I]))-.001*cfg['upper_outer_flat_mm']*smooth((t[I]-.76)/.22)
     q[I,:,0]+=ex[:,None]*x[:,None]*(.23*v+.77*v*v)[None,:]
     q[I,:,2]+=z[:,None]*v[None,:]
     q[I,:,1]-=.001*cfg['upper_bulge_mm']*(.82+.18*np.sin(g*1.27+.6))*f[None,:]+.001*cfg['upper_forward_mm']*v[None,:]
    else:
     q[I,:,0]+=ex[:,None]*.001*cfg['lower_outer_mm']*(.25+.75*outer[I])[:,None]*v[None,:]
     q[I,:,2]-=.001*cfg['lower_length_mm']*(.46+.54*np.sin(np.pi*t[I]))[:,None]*v[None,:]
     q[I,:,1]-=.001*cfg['lower_bulge_mm']*(.75+.25*np.sin(g*1.75+.4))*f[None,:]+.001*cfg['lower_forward_mm']*v[None,:]
    for i in I:
     gain=cfg['upper_core_gain']if band==1 and i==core else cfg['upper_sat_gain']if band==1 else cfg['lower_gain']
     r[i]*=1+gain*f
 q[:,:3]=P[:,:3];r[:,:3]=R[:,:3];r[:,-1]=R[:,-1]
 out=P.copy();rad=R.copy();accepted=[]
 for i in range(len(P)):
  for k in (1.,.80,.60,.40,.20,0.):
   pp=(P[i]+k*(q[i]-P[i])).astype('<f4');rr=(R[i]+k*(r[i]-R[i])).astype('<f4')
   a=_guard(pp,rr,F,S,E,0.)
   if a is None:continue
   okay=True
   for pt in pp[3:]:
    h,no,_,_=F.nearest(Vector(pt));no=no if no.y<=0 else -no
    if (Vector(pt)-h).dot(no)<=0:okay=False;break
   if okay:
    out[i]=pp;rad[i]=rr;accepted.append(k);break
  else:raise ValueError('Native lash baseline itself not certified')
 a=_probe(P,R,F,S,E);b=_probe(out,rad,F,S,E);rep=_pair_report(a,b)
 strengths=np.asarray(accepted);changed=(out!=P).any((1,2));oldlen=np.linalg.norm(np.diff(P.astype(float),axis=1),axis=2).sum(1);newlen=np.linalg.norm(np.diff(out.astype(float),axis=1),axis=2).sum(1)
 report={'decision':'PASS'if _pass(rep) and not(b['axis'] or b['cap'])and np.all(strengths[upper]>=.20)and np.all(strengths[~upper]>=.20)and (strengths>=.60).mean()>=.80 else 'HOLD','count':len(P),'changed':int(changed.sum()),'root_first3_exact':bool(np.array_equal(out[:,:3],P[:,:3])and np.array_equal(rad[:,:3],R[:,:3])),'strength_counts':{str(k):int((strengths==k).sum())for k in np.unique(strengths)},'strength_by_band':{str(k):{str(z):int(((reg==k)&(strengths==z)).sum())for z in np.unique(strengths)}for k in (1,2)},'max_move_mm':float(np.linalg.norm(out-P,axis=2).max()*1000),'length_ratio':{str(k):np.quantile(newlen[reg==k]/oldlen[reg==k],[0,.5,1]).tolist()for k in (1,2)},'position_sha256':sha(out),'radius_sha256':sha(rad),'probe':rep}
 print('D311_LASH_STYLE',report,flush=True)
 if report['decision']!='PASS':return report
 d.attributes['position'].data.foreach_set('vector',out.reshape(-1,3).ravel());d.attributes['radius'].data.foreach_set('value',rad.ravel());d.update_tag()
 mat=d.materials[0].copy();mat.name=prefix+' | Dimensional curled lash fibers';d.materials[0]=mat
 for n in mat.node_tree.nodes:
  if n.type=='VALTORGB':
   for e in n.color_ramp.elements:
    e.color=(*tuple(float(c)*cfg['pigment_scale']for c in e.color[:3]),1.)
  if n.type=='BSDF_HAIR_PRINCIPLED':
   n.inputs['Roughness'].default_value=cfg['roughness'];n.inputs['Radial Roughness'].default_value=cfg['radial_roughness']
 P2,R2,N2,A2=_read(o);assert np.array_equal(P2,out)and np.array_equal(R2,rad)and np.array_equal(N2,N)and all(np.array_equal(A[k],A2[k])for k in A if k not in ('position','radius'))
 return report
