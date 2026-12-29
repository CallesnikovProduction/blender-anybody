"""Fit one focal hypothesis per plan + a joint pose sequence to BASELINE anchors. No cheek enters fit.
Trace normals are measured in original pixel space; fitted candidates cannot regenerate cameras.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser()
p.add_argument('--annotations',type=Path,required=True)
p.add_argument('--manifest',type=Path,required=True)
p.add_argument('--baseline',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
ann=json.loads(a.annotations.read_text()); manifest={r['file']:r for r in json.loads(a.manifest.read_text())}
geo=np.load(a.baseline)['face']; r=ann['family']; fs=list(ann['frames']); names=[r+'_'+k for k in fs]
x0,y0,x1,y1=ann['comparison_crop_xyxy'];W,H=x1-x0,y1-y0; nw,nh=ann['native_size']; wa,ha=ann['annotation_size']
scale=np.array([W/wa,H/ha]);origin=np.array([nw/2-x0,nh/2-y0]); a.out.mkdir(parents=True,exist_ok=True)
D=np.array([[1.,0,0],[0,0,-1],[0,1,0]])
labels={k:dict(fit=np.asarray(v['fit']), held=np.asarray(v['held']),trace=np.asarray(v['trace'])) for k,v in ann['frames'].items()}
fps=np.array([manifest['frame-'+k+'.png']['t_source_s'] for k in fs])
if not np.all(np.diff(fps)>0):raise ValueError('bad source PTS')
fit_ids=ann['fit_order']; held_ids=ann['held_order'];P=geo[fit_ids]
if len(P)<6: raise ValueError('need >=6 fit correspondences per sampled pose')
bounds0=[-.30,-1.15,-1.05,-.65,-.65,.10];bound1=[.30,1.15,1.05,.65,.65,2.4]
# Visually level/slightly low view through V04_07–11. A free proposal jumped from -7 to +34 deg
# despite continuous sampled scene. Use broad fixed x-rotation prior (~±17 deg), not cheek evidence.
data={}; outputs={}; frozen={}
for lens in [26,38,55]:
 f=nw*lens/36
 def project(pts,v):
  R=Rotation.from_rotvec(v[:3]).as_matrix()@D
  q=pts@R.T+v[3:];return origin+q[:,:2]*(f/q[:,2,None])
 def per(k,v):
  t=labels[k]['fit']; pred=project(P,v)
  return ((pred-t[:,:2]*scale)/(t[:,2,None]*np.mean(scale))).ravel()
 # Global continuous sequence regularization only stabilizes weakly identified pose branches.
 def loss(poses):
  pp=poses.reshape(-1,6)
  rows=np.concatenate([per(k,p) for k,p in zip(fs,pp)])
  dif=np.diff(pp,axis=0);dt=np.diff(fps)[:,None]
  # one-sigma typical rotation over dt, no fixed head orientation and no coupling to candidates
  return np.r_[rows,(dif[:,:3]/(.06+.16*dt)).ravel(),(dif[:,3:]/(.02+.14*dt)).ravel()]
 best=None
 for yaw in [-.5,0,.4]:
  v=np.array([.08,yaw,-.08,.0,-.015,.33*lens/38])
  rr=least_squares(loss,np.tile(v,len(fs)),bounds=(np.tile(bounds0,len(fs)),np.tile(bound1,len(fs))),loss='soft_l1',f_scale=1.5,max_nfev=650)
  if best is None or rr.cost<best.cost:best=rr
 for k,key,pv in zip(fs,names,best.x.reshape(-1,6)):
  R=Rotation.from_rotvec(pv[:3]).as_matrix()@D
  mat=np.eye(4); mat[:3,:3]=R.T@np.diag([1,-1,-1]); mat[:3,3]=-R.T@pv[3:]
  out=dict(matrix_world=mat.tolist(),lens_mm=float(f*36/W),shift_x=float((W/2-origin[0])/W),shift_y=float((origin[1]-H/2)/W),width=W,height=H)
  src=manifest['frame-'+k+'.png'];data.setdefault(key,dict(source=src,source_crop=[x0,y0,x1,y1],paper='working clip only',hypotheses={}))
  def result(tag,idx):
   t=labels[k][tag]; exp=t[:,:2]*scale; pr=project(geo[idx],pv)
   return [dict(vid=int(j),xy=list(e),projected=list(c),error_px=float(np.linalg.norm(e-c)),uncertainty_px=float(s*np.mean(scale))) for j,e,c,s in zip(idx,exp,pr,t[:,2])]
  fit=result('fit',fit_ids); held=result('held',held_ids)
  t=labels[k]['trace']; fixed=t[:,:2]*scale
  tang=np.gradient(fixed,axis=0); norm=np.column_stack((-tang[:,1],tang[:,0]));norm/=np.linalg.norm(norm,axis=1,keepdims=True)
  gaze=mat[:3,3]
  if k not in frozen:
   frozen[k]=[dict(xy=list(p),normal_out=list(d),uncertainty_px=float(s*np.mean(scale))) for p,d,s in zip(fixed,norm,t[:,2])]
  rms=lambda rows: float(np.sqrt(np.mean([d['error_px']**2 for d in rows])))
  data[key]['trace']=frozen[k]
  data[key]['hypotheses'][str(lens)]=dict(camera=out,rotvec_before_nominal_camera_axes=pv[:3].tolist(),fit=fit,held_from_fit=held,fit_rms_px=rms(fit),held_rms_px=rms(held),camera_azimuth_deg=float(np.rad2deg(np.arctan2(gaze[0],-gaze[1]))),camera_elevation_deg=float(np.rad2deg(np.arctan2(gaze[2],np.hypot(*gaze[:2])))))
  outputs[key+'_'+str(lens)]=out
  print(key,lens,round(rms(fit),2),round(rms(held),2),round(data[key]['hypotheses'][str(lens)]['camera_azimuth_deg'],1))
(a.out/'frozen-all-lenses.json').write_text(json.dumps(outputs,indent=2))
(a.out/'frozen-primary.json').write_text(json.dumps({key:outputs[key+'_38'] for key in names},indent=2))
(a.out/'frozen-calibration.json').write_text(json.dumps(data,indent=2))
