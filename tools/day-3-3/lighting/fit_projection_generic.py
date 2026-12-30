"""Private registration from explicit mesh/mark files; no embedded subject data. No model edits. CV y-down, positive Z camera."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('--mesh',type=Path,required=True);p.add_argument('--marks',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--nose-ids',type=int,nargs=2,required=True);p.add_argument('--chin-ids',type=int,nargs='+',required=True);p.add_argument('--alar-ids',type=int,nargs=2,required=True);p.add_argument('--anchor-span',type=float,required=True,help='approximate model-scale initializer; not observed-human size');a=p.parse_args();m=np.load(a.mesh);v=m['v0'];tri=m['t0'];su=m['v1'];st=m['t1'];q=json.loads(a.marks.read_text());o={'schema':'frozen-camera-envelope-v1','mesh_sha256':hashlib.sha256(a.mesh.read_bytes()).hexdigest(),'marks_sha256':hashlib.sha256(a.marks.read_bytes()).hexdigest(),'panels':{}}
R0=np.array([[1,0,0],[0,0,-1],[0,1,0.]])
def project(P,R,t,f,c):
 Q=P@R.T+t; return Q[:,:2]/Q[:,2:]*f+c
# Left face-only visible outline: outer extrema of projected skin triangles at each y. Face-support union not used because shoulders interfere.
def edge(P,T,y):
 A=P[T[:,[0,1,2]]].reshape(-1,2);B=P[T[:,[1,2,0]]].reshape(-1,2);dy=B[:,1]-A[:,1];sel=(np.minimum(A[:,1],B[:,1])<=y)&(np.maximum(A[:,1],B[:,1])>=y)&(abs(dy)>1e-8)
 if not sel.any(): return float('nan')
 return float(np.min(A[sel,0]+(B[sel,0]-A[sel,0])*(y-A[sel,1])/dy[sel]))
def trace(P,T,rows):return np.array([edge(P,T,y) for x,y,s in rows])
for name,b in q['panels'].items():
 w,h=b['size'];A=np.array(b['marks_a']);B=np.array(b['marks_b']);sig=np.array(b['sigma']); rows=np.array(b['trace'],float);oc={'size':[w,h],'source_crop':b['source_crop'],'status':b.get('status','approximate family; not calibration'),'cases':[],'trace':rows.tolist(),'held':b['held']};o['panels'][name]=oc
 for mir in (False,True):
  P=v[b['mirror_ids'] if mir else b['ids']];
  # When mirroring, source marks are reversed in x while each landmark changes named model side.
  for f in b['focal']:
   for cent in b['center']:
    c=np.array(cent,float);c[0]=(w-1-c[0]) if mir else c[0]
    for tag,mark in [('a',A),('b',B),('mid',(A+B)/2)]:
     M=mark.copy().astype(float);M[:,0]=w-1-M[:,0] if mir else M[:,0];
     depth=f*a.anchor_span/abs(M[3,0]-M[0,0]);t0=np.r_[(M.mean(0)-c)*depth/f,depth]-R0@P.mean(0)
     def fun(x):
      R=Rotation.from_rotvec(x[:3]).as_matrix();t=x[3:];return ((project(P,R,t,f,c)-M)/sig[:,None]).ravel()
     best=None
     for yaw in [-25,0,25]:
      R=R0@Rotation.from_euler('z',yaw,degrees=True).as_matrix();x0=np.r_[Rotation.from_matrix(R).as_rotvec(),t0];z=least_squares(fun,x0,loss='soft_l1',f_scale=1.5,max_nfev=200)
      rr=Rotation.from_rotvec(z.x[:3]).as_matrix();tt=z.x[3:];pos=-rr.T@tt;depths=(P@rr.T+tt)[:,2];
      if pos[1]>=0 or depths.min()<=.05:continue
      if best is None or z.cost<best.cost:best=z
     if best is None:continue
     R=Rotation.from_rotvec(best.x[:3]).as_matrix();t=best.x[3:];pos=-R.T@t;mat=np.column_stack((R.T@np.diag([1,-1,-1]),pos));
     def pr(X):
      u=project(X,R,t,f,c);u[:,0]=w-1-u[:,0] if mir else u[:,0];return u
     proj=pr(v);tr=trace(proj,tri,rows);res=rows[:,0]-tr
     # positive residual = projected model wider on visible side; positive delta = inward shift
     wx=np.zeros_like(v);wx[:,0]=np.sign(v[:,0])*.001;dp=np.zeros_like(v);dp[:,1]=-.001;hz=np.zeros_like(v);hz[:,2]=-.001
     # Same finite perturbations globally on face; diagnostic derivatives only, not a local sculpt prescription.
     dif={k:((trace(pr(v+d),tri,rows)-trace(pr(v-d),tri,rows))/2).tolist() for k,d in [('width_plus1mm',wx),('forward_plus1mm',dp),('lower_plus1mm',hz)]}
     nose=pr(v[a.nose_ids]);chin=pr(v[a.chin_ids]);hobs=b['held']['chin'];chres=(chin-np.array(hobs[:2])).tolist();
     anchors=project(P,R,t,f,c)-M;held=None
     if 'alar' in b['held']:
      ha=b['held']['alar'];id=a.alar_ids[1] if mir else a.alar_ids[0];held=(pr(v[[id]])[0]-np.array(ha[:2])).tolist()
     oc['cases'].append(dict(mirror=mir,f=f,c=c.tolist(),tag=tag,camera_matrix_world=mat.tolist(),R=R.tolist(),t=t.tolist(),fit_rms=float(np.sqrt(np.mean(np.sum(anchors**2,axis=1)))),fit_normalized_rms=float(np.sqrt(np.mean(np.sum((anchors/sig[:,None])**2,axis=1)))),anchor_residuals=anchors.tolist(),yaw_deg=float(np.degrees(np.arctan2(pos[0],-pos[1]))),elevation_deg=float(np.degrees(np.arctan2(pos[2],np.hypot(pos[0],pos[1])))),trace_model=tr.tolist(),signed_residual=res.tolist(),derivative=dif,chin_projected=chin.tolist(),chin_residual=chres,alar_residual=held,nose= nose.tolist(),model_face_ymax=float(proj[:,1].max()),support_top_projected=pr(su[np.argmax(su[:,2])][None,:])[0].tolist()))
 if not oc['cases']:raise RuntimeError('No valid camera '+name)
 # Bounds are explicit: retain all physical solutions; report best RMS and spread, don't silently pick contour-favourable cases.
 oc['summary']={};cases=oc['cases']
 for k in ['fit_rms','fit_normalized_rms','yaw_deg','elevation_deg']:
  x=np.array([r[k] for r in cases]);oc['summary'][k]=[float(x.min()),float(x.max())]
 for k in ['signed_residual','chin_residual']:
  x=np.array([r[k] for r in cases]);oc['summary'][k]=[np.nanmin(x,axis=0).tolist(),np.nanmax(x,axis=0).tolist()]
 for k in cases[0]['derivative']:
  x=np.array([r['derivative'][k] for r in cases]);oc['summary'][k]=[np.nanmin(x,axis=0).tolist(),np.nanmax(x,axis=0).tolist()]
 print(name,len(cases),json.dumps(oc['summary'],ensure_ascii=False))
a.out.write_text(json.dumps(o,indent=2,allow_nan=False))
