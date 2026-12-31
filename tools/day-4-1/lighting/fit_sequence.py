"""Generic, local frozen video camera envelope using explicit source marks and mesh arrays.
No media reading, no camera or contour refit for candidate. Positive signed row-normal
residual denotes model outside the observed exposed silhouette. Source metric is px;
mesh length units and finite differences are model-native only.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

def args():
 p=argparse.ArgumentParser();p.add_argument('--mesh',type=Path,required=True);p.add_argument('--marks',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--focal',nargs='+',type=float,required=True);p.add_argument('--centers',type=float,nargs='+',required=True);p.add_argument('--ids',type=int,nargs=6,required=True);p.add_argument('--mirror-ids',type=int,nargs=6,required=True);p.add_argument('--span',type=float,required=True);p.add_argument('--yaw-bounds',type=Path,required=True);return p.parse_args()

def project(v,R,t,f,c):
 q=v@R.T+t
 return q[:,:2]/q[:,2,None]*f+c

def row_edge(P,T,rows):
 tri=P[T]; A=tri[:,[0,1,2]].reshape(-1,2); B=tri[:,[1,2,0]].reshape(-1,2);dy=B[:,1]-A[:,1];out=[]
 for x,y,side in rows:
  k=(np.minimum(A[:,1],B[:,1])<=y)&(np.maximum(A[:,1],B[:,1])>=y)&(abs(dy)>1e-9)
  if not k.any():out.append(float('nan'));continue
  ex=A[k,0]+(B[k,0]-A[k,0])*(y-A[k,1])/dy[k];out.append(float(ex.min() if side=='left' else ex.max()))
 return np.asarray(out)

def rv(a):return Rotation.from_rotvec(a).as_matrix()
def rot(a): return Rotation.from_matrix(a).as_rotvec()
def matrix(R,t):
 mat=np.eye(4);mat[:3,:3]=R.T@np.diag([1,-1,-1]);mat[:3,3]=-R.T@t;return mat

def row_normals(tr):
 n=np.empty((len(tr),2))
 for i,k in enumerate(tr):
  same=[j for j,s in enumerate(tr) if s['side']==k['side']]
  last=max([j for j in same if j<i],default=i);nxt=min([j for j in same if j>i],default=i)
  x0,y0=tr[last]['xy'];x1,y1=tr[nxt]['xy'];d=(x1-x0)/(y1-y0) if abs(y1-y0)>1e-10 else 0
  n[i]=np.array([1,-d])*(1 if k['side']=='right' else -1)/math.hypot(1,d)
 return n

def fit_one(v,tv,V,good,marks0,sigma,ids,mirror,f,c,W,span,bounds,prev=None):
 # Stress marks physically in image coordinate before optional mirror. Multi-start pose only; intrinsics frozen per plan.
 M=np.array(marks0)[good]; sg=np.array(sigma)[good]; P=V[np.array(ids)[good]]
 if mirror:M=M.copy();M[:,0]=W-1-M[:,0]
 # approximate scale from near canthus chord, not observed-person mm
 depth=f*span/max(np.linalg.norm(M[0]-M[1]),1.)
 R0=np.array([[1.,0,0],[0,0,-1],[0,1,0.]])
 def fun(z):
  R=rv(z[:3]);t=z[3:]; projected=project(P,R,t,f,c);return ((projected-M)/sg[:,None]).ravel()
 best=None
 starts=[]
 if prev is not None:starts.append(prev)
 for yaw in (-70,-40,-10,10,40,70):
  R=R0@Rotation.from_euler('z',yaw,degrees=True).as_matrix();t=np.r_[(M.mean(0)-c)*depth/f,depth]-R@P.mean(0);starts.append(np.r_[rot(R),t])
 for z0 in starts:
  try:r=least_squares(fun,z0,loss='soft_l1',f_scale=1.25,max_nfev=135)
  except (ValueError, FloatingPointError):continue
  R=rv(r.x[:3]);t=r.x[3:];pos=-R.T@t; yaw=math.degrees(math.atan2(pos[0],-pos[1]));el=math.degrees(math.atan2(pos[2],math.hypot(pos[0],pos[1])));dist=np.linalg.norm(pos)
  sign_expected=1 if mirror else -1
  # This video-specific qualitative signed yaw interval is explicitly supplied externally.
  ylo,yhi,elo,ehi=bounds
  if pos[1]>=0 or (P@R.T+t)[:,2].min()<.07 or not (.12<=dist<=1.4) or not(ylo<=sign_expected*yaw<=yhi) or not(elo<=el<=ehi):continue
  if best is None or r.cost<best[0]:best=(r.cost,r.x,R,t,yaw,el,float(dist))
 if best is None:return None
 cost,z,R,t,yaw,el,dist=best;A=project(P,R,t,f,c)-M
 return {'R':R.tolist(),'t':t.tolist(),'camera_matrix_world':matrix(R,t).tolist(),'yaw_deg':yaw,'elevation_deg':el,'distance_model_units':dist,'fit_rms':float(np.sqrt(np.mean((A**2).sum(1)))),'fit_normalized_rms':float(np.sqrt(np.mean(((A/sg[:,None])**2).sum(1)))),'anchor_residuals_px':A.tolist(),'anchor_ids':np.array(ids)[good].tolist(),'projected_anchors_px':(M+A).tolist(),'anchor_observed_for_projection_px':M.tolist(),'optimizer_state':z.tolist()}

def main():
 a=args(); m=np.load(a.mesh);v=m['v0'];tri=m['t0']; marks=json.loads(a.marks.read_text()); W,H=marks['image_size']; bounds=json.loads(a.yaw_bounds.read_text());cent=np.array(a.centers).reshape(-1,2)
 out={'schema':'frozen-video-camera-family-v1','mesh_sha256':hashlib.sha256(a.mesh.read_bytes()).hexdigest(),'marks_sha256':hashlib.sha256(a.marks.read_bytes()).hexdigest(),'coordinate_system':marks['coordinate_system'],'normal_convention':marks['normal_convention'],'image_size':[W,H],'fit_uses':'core canthi & approximate tip/subnasale; never the cheek/jaw/chin held contours; nasal tip/base not validated by these cases','admissibility':'same f, c, mirror and mark stress per 9-frame sequence; per-frame R,t independently estimated, adjacent pose jump >15deg / large anchor residual normalized RMS>1.60 rejected; broad physical yaw/elevation bounds predeclared; no contour-based filtering','focal_px':a.focal,'principal_points':cent.tolist(),'mark_stress':['nominal','width+offset','width-offset'],'frames':marks['frames'],'families':[],'summary':{}}
 recs=sorted(marks['frames'].items(),key=lambda kv:float(kv[1]['pts_seconds']))
 for key,F in recs:
  normals=row_normals(F['trace'])
  for r,n in zip(F['trace'],normals):r['normal_visible']=n.tolist()
 for f in a.focal:
  for cent0 in cent:
   for mir in (False,True):
    c=cent0.copy();c[0]=W-1-c[0] if mir else c[0]
    ids=a.mirror_ids if mir else a.ids
    for stress in [-1,0,1]:
     tag={-1:'width-offset',0:'nominal',1:'width+offset'}[stress]; fam={'family_id':f'f{f:g}_c{cent0[0]:g}_{cent0[1]:g}_mirror{int(mir)}_{tag}','f':f,'c_original':cent0.tolist(),'c':c.tolist(),'mirror':mir,'mark_variant':tag,'views':{},'acceptable_all':True,'admissibility_reasons':[]};prev=None;group=None;prevR=None
     for n,F in recs:
      good=np.array([x is not None for x in F['anchors']]);sg=np.array([float(x) if x is not None else np.nan for x in F['sigma_px']]);mk=np.array([x if x is not None else [np.nan,np.nan] for x in F['anchors']],float)
      # Alternative mark perturbations challenge projected head width and nose depth; not independent annotators.
      delta=np.array([[-.45,0],[.25,.2],[-.25,-.2],[.45,0],[.22,-.25],[.20,.25]])*sg[:,None]
      mk=mk+stress*delta
      if group!=F['group']:prev=None;prevR=None;group=F['group']
      q=fit_one(v,tri,v,good,mk,sg,ids,mir,float(f),c,W,a.span,bounds[group],prev)
      if q is None:
       fam['views'][n]={'admissible':False,'reason':'no physically valid fit'};fam['acceptable_all']=False;fam['admissibility_reasons'].append(n+':no physical pose');prev=None;prevR=None;continue
      R=np.asarray(q['R']);t=np.asarray(q['t']);pose_jump=float(np.degrees(Rotation.from_matrix(R@prevR.T).magnitude())) if prevR is not None else 0.0
      q['adjacent_rotation_delta_deg']=pose_jump; q['f']=f;q['c']=c.tolist();q['mirror']=mir;q['frame']=int(n);q['pts_seconds']=F['pts_seconds'];q['size']=[W,H];q['admissible']=bool(q['fit_normalized_rms']<=1.60 and pose_jump<=15.)
      if not q['admissible']:fam['acceptable_all']=False;fam['admissibility_reasons'].append(n+':anchor error or adjacent pose discontinuity')
      def pr(X):
       s=project(X,R,t,f,c);s[:,0]=W-1-s[:,0] if mir else s[:,0];return s
      rows=[(*m['xy'],m['side']) for m in F['trace']]; normals=np.array([m['normal_visible'] for m in F['trace']]);obs=np.array([r[0] for r in rows]);edge=row_edge(pr(v),tri,rows)
      q['trace_model_x_px']=edge.tolist();q['signed_normal_px']=((edge-obs)*normals[:,0]).tolist()
      wx=np.zeros_like(v);wx[:,0]=np.sign(v[:,0])*.001;fw=np.zeros_like(v);fw[:,1]=-.001
      q['sensitivity_model_unit_001_px']={k:(((row_edge(pr(v+d),tri,rows)-row_edge(pr(v-d),tri,rows))/2)*normals[:,0]).tolist() for k,d in [('uniform_wider',wx),('uniform_anterior',fw)]}
      # projected lower face endpoint not presumed homologous to a landmark, no whole head chin optimization.
      q['model_face_bottom_x_y_px']=pr(v)[np.argmax(pr(v)[:,1])].tolist();q.pop('optimizer_state');fam['views'][n]=q;prev=np.r_[rot(R),t];prevR=R
     out['families'].append(fam)
 for n,F in recs:
  views=[z['views'][n] for z in out['families'] if z['acceptable_all']];local=[z['views'][n] for z in out['families'] if z['views'][n].get('admissible')];q={'joint_family_n':len(views),'local_family_n':len(local)}
  for k,arr in [('joint',views),('local',local)]:
   if not arr:continue
   e=np.array([z['signed_normal_px'] for z in arr]);unc=np.array([t['sigma_px'] for t in F['trace']]);q[k]={'fit_rms_range_px':[float(min(z['fit_rms'] for z in arr)),float(max(z['fit_rms'] for z in arr))],'yaw_range_deg':[float(min(z['yaw_deg'] for z in arr)),float(max(z['yaw_deg'] for z in arr))],'elevation_range_deg':[float(min(z['elevation_deg'] for z in arr)),float(max(z['elevation_deg'] for z in arr))],'signed_normal_range_px':np.stack([np.nanmin(e,0),np.nanmax(e,0)],axis=1).tolist(),'signed_normal_median_px':np.nanmedian(e,0).tolist(),'positive_beyond_sigma':np.sum(e>unc,axis=0).tolist(),'negative_beyond_sigma':np.sum(e<-unc,axis=0).tolist(),'all_sensitivity_abs_max_px':{name:float(np.nanmax(np.abs([z['sensitivity_model_unit_001_px'][name] for z in arr]))) for name in arr[0]['sensitivity_model_unit_001_px']}}
  out['summary'][n]=q
 def sanitize(x):
  if isinstance(x,float) and not np.isfinite(x):return None
  if isinstance(x,list):return [sanitize(v) for v in x]
  if isinstance(x,dict):return {k:sanitize(v) for k,v in x.items()}
  return x
 a.out.write_text(json.dumps(sanitize(out),indent=1,allow_nan=False)+'\n'); print('total families',len(out['families']),'joint admissible',sum(q['acceptable_all'] for q in out['families']));print(json.dumps(out['summary'],indent=1))
if __name__=='__main__':main()
