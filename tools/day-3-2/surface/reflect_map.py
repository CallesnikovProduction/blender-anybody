"""Ideal reflected window footprint & Fresnel weights on existing two-interface eye.
Not a Cycles render or complete estimator: no roughness convolution, internal
multibounce, surface shadowing, light energy, lens PSF, absorption or tissue radiance.
No geometry/material changes. Uses sampled exact direct geometry maps.
"""
import argparse,hashlib,json,sys,math
from pathlib import Path
from collections import Counter
import bpy,numpy as np
from mathutils import Vector
sys.dont_write_bytecode=True
P=argparse.ArgumentParser()
P.add_argument('--tools',required=True,type=Path);P.add_argument('--maps',required=True,type=Path);P.add_argument('--preset',required=True,type=Path)
P.add_argument('--source-sha',required=True);P.add_argument('--out',required=True,type=Path);P.add_argument('--scene-index',required=True,type=int);P.add_argument('--prefix',required=True)
a=P.parse_args(sys.argv[sys.argv.index('--')+1:]);sys.path.insert(0,str(a.tools))
from ray_common import camera,Mesh,digest,EPS,N_CORNEA,N_CHAMBER,transmit
from exit_map import path
assert digest(bpy.data.filepath)==a.source_sha
summary=json.loads((a.maps/'summary.json').read_text());assert summary['source_sha']==a.source_sha and summary['preset_sha']==digest(a.preset)
preset=json.loads(a.preset.read_text())
s=next(s for s in bpy.data.scenes if s.name.startswith(f'{a.scene_index:02d} |'));bpy.context.window.scene=s;bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
shells={sid:Mesh(s.objects[f'{a.prefix} | Corneal shell {sid}'],'cornea',sid,dg) for sid in ('R','L')}
opaque=[]
for side in ('R','L'):
 for role,suffix in [('sclera','Scleral volume'),('iris','Iris diaphragm'),('pupil','Pupil baffle')]:
  opaque.append(Mesh(s.objects[f'{a.prefix} | {suffix} {side}'],role,side,dg))
for name in ('FaceFit and folded lid margins','Cranial vault and cervical support'):
 opaque.append(Mesh(s.objects[f'{a.prefix} | {name}'],'skin','-',dg))
keys={}
for key in ('window_left','window_right'):
 _,pos,width,_,height=preset['lights'][key][0];c=Vector(pos)
 M=(Vector(preset['light_aim'])-c).to_track_quat('-Z','Y').to_matrix()
 keys[key]=(c,Vector(M.col[0]),Vector(M.col[1]),Vector(M.col[2]),width,height)
def F(n1,n2,ci):
 ci=max(0.,min(1.,abs(ci)));ss=(n1/n2)**2*(1-ci*ci)
 if ss>=1:return 1.
 ct=math.sqrt(max(0,1-ss))
 return .5*(((n1*ci-n2*ct)/(n1*ci+n2*ct))**2+((n2*ci-n1*ct)/(n2*ci+n1*ct))**2)
def window_hit(p,d,key):
 C,U,V,N,w,h=keys[key];den=N.dot(d)
 if abs(den)<1e-9:return False
 t=N.dot(C-p)/den
 if t<=0:return False
 v=p+t*d-C
 return abs(v.dot(U))<=w/2 and abs(v.dot(V))<=h/2
rows={}
for mode in summary['mode_names']:
 n=np.load(a.maps/f'{mode}.npz');M=n['class_maps'];side=n['eye_side'];h,w=side.shape;m=preset['modes'][mode];cam,right,up,d=camera(preset,m);step=m['span']/w
 vals=np.zeros((4,h,w),float);counts={}
 for sid,code in [('R',1),('L',2)]:
  points=[];eye=shells[sid]
  for y,x in np.argwhere((M[0]==summary['class_names'].index('outer_cornea'))&(side==code)):
   o=cam+float((x+.5-w/2)*step)*right+float((h/2-y-.5)*step)*up
   f=eye.hit(o,d,True)
   assert f is not None
   if f[4]!=0:continue
   _,_,p,N,_=f;refl=(d-2*d.dot(N)*N).normalized();front=F(1,N_CORNEA,d.dot(N))
   wh=[int(window_hit(p,refl,key)) for key in keys]
   vals[0,y,x]=front;vals[1,y,x],vals[2,y,x]=wh
   cls,_,back,_,_=path(f,d,opaque,True)
   if back is None or not cls.startswith('after_back_'):bv=np.nan
   else:
    tr=transmit(d,N,1,N_CORNEA)
    bv=F(N_CORNEA,N_CHAMBER,tr.dot(back[3])) if tr is not None else np.nan
   vals[3,y,x]=bv
   points.append([int(x),int(y),front,*wh,bv])
  if points:
   pts=np.array(points);g={}
   for n,key in enumerate(keys):
    q=pts[pts[:,n+3]>0]
    g[key]={'direct_ideal_window_samples':len(q),'center_xy':q[:,:2].mean(axis=0).round(3).tolist() if len(q) else None,'F_front_median':round(float(np.median(q[:,2])),5) if len(q) else None}
   counts[sid]={'n_front':len(pts),'front_F_p10_50_90':np.percentile(pts[:,2],[10,50,90]).round(6).tolist(),'through_boundary_BACK_F_p10_50_90':np.nanpercentile(pts[:,5],[10,50,90]).round(6).tolist() if np.isfinite(pts[:,5]).any() else None,'keys':g}
 rows[mode]=counts;np.savez_compressed(a.out.parent/(mode+'-reflect.npz'),front_F=vals[0],left=vals[1].astype(np.uint8),right=vals[2].astype(np.uint8),back_F=vals[3])
a.out.write_text(json.dumps({'source_sha':a.source_sha,'preset_sha':summary['preset_sha'],'scope':__doc__,'rows':rows},indent=2)+'\n')
assert digest(bpy.data.filepath)==a.source_sha
