"""Score evaluated mesh projections against unchanged camera family and supplied held marks. No fit or anatomy edits."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--envelope',type=Path,required=True);p.add_argument('--marks',type=Path,required=True);p.add_argument('--upper-marks',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--nose-ids',type=int,nargs=2,required=True);p.add_argument('--chin-ids',type=int,nargs='+',required=True);a=p.parse_args();envelope=json.loads(a.envelope.read_text());marks=json.loads(a.marks.read_text())['panels'];upper=json.loads(a.upper_marks.read_text());data=[np.load(a.baseline),np.load(a.candidate)];out={'inputs':{k:hashlib.sha256(getattr(a,k).read_bytes()).hexdigest() for k in ('baseline','candidate','envelope','marks','upper_marks')},'panels':{}}
assert out['inputs']['baseline']==envelope['mesh_sha256']
def extremum(P,T,row,axis,maxval=False):
 A=P[T[:,[0,1,2]]].reshape(-1,2);B=P[T[:,[1,2,0]]].reshape(-1,2);d=B[:,axis]-A[:,axis];sel=(np.minimum(A[:,axis],B[:,axis])<=row)&(np.maximum(A[:,axis],B[:,axis])>=row)&(abs(d)>1e-8)
 if not sel.any():raise ValueError(f'No projected geometry on row/column {row}')
 vals=A[sel,1-axis]+(B[sel,1-axis]-A[sel,1-axis])*(row-A[sel,axis])/d[sel]
 return float(vals.max() if maxval else vals.min())
for name,pan in envelope['panels'].items():
 b=marks[name];obs=(np.array(b['marks_a'])+b['marks_b'])/2;span=np.linalg.norm(obs[3]-obs[0]);yobs=b['held']['chin'][1]; rows=np.array(b['trace']);up=np.array(upper[name]);res=[]
 for r in pan['cases']:
  R,t,f,c=np.array(r['R']),np.array(r['t']),r['f'],np.array(r['c']);w,h=pan['size']
  def proj(P):
   Q=P@R.T+t;U=Q[:,:2]/Q[:,2:]*f+c;U[:,0]=w-1-U[:,0] if r['mirror'] else U[:,0];return U
  values=[]
  for m in data:
   v=m['v0'];S=m['v1'];P=proj(v);Ps=proj(S);T=m['t0'];Ts=m['t1'];nose=proj(v[a.nose_ids]);chin=proj(v[a.chin_ids]);face=np.c_[rows[:,0],rows[:,1]];trace=rows[:,0]-np.array([extremum(P,T,y,1) for x,y,s in rows]);Q=np.concatenate([P,Ps]);TT=np.concatenate([T,Ts+len(P)]);upper_gap=np.array([extremum(Q,TT,x,0)-y for x,y,s in up]);lower_rel=P[:,1].max()-nose[1,1]-(yobs-obs[5,1]);values.append(dict(face_trace=trace.tolist(),upper_gap=upper_gap.tolist(),lower_rel=float(lower_rel),lower_ratio=float((P[:,1].max()-nose[1,1])/span),nose=nose.tolist(),chin=chin.tolist()))
  res.append({'camera':{'mirror':r['mirror'],'f':r['f'],'c':r['c'],'tag':r['tag']},'baseline':values[0],'candidate':values[1]})
 psummary={};old=np.array([r['baseline']['face_trace'] for r in res]);new=np.array([r['candidate']['face_trace'] for r in res]);advance=np.abs(old)-np.abs(new);rel=advance/rows[:,2];p=rel.mean(1);psum=lambda z:[float(np.min(z)),float(np.max(z))];psum2=lambda z:[np.min(z,axis=0).tolist(),np.max(z,axis=0).tolist()]
 psummary['trace']={'baseline_signed_px':psum2(old),'candidate_signed_px':psum2(new),'mean_abs_gain_px':psum(advance.mean(1)),'mean_sigma_gain':psum(p),'positive_cases':int((p>0.001).sum()),'regress_cases':int((p<-.001).sum()),'cases_gt1sigma':int((p>1).sum()),'rows_gt_sigma_gain':(rel>1).sum(axis=0).tolist(),'rows_gt_sigma_regression':(rel<-1).sum(axis=0).tolist()}
 old=np.array([r['baseline']['lower_rel'] for r in res]);new=np.array([r['candidate']['lower_rel'] for r in res]);gain=np.abs(old)-np.abs(new);sig=b['held']['chin'][2];psummary['lower_rel']={'baseline_signed_px':psum(old),'candidate_signed_px':psum(new),'gain_px':psum(gain),'positive_cases':int((gain>.001).sum()),'regress_cases':int((gain<-.001).sum()),'gt_sigma_gain':int((gain>sig).sum()),'baseline_gt_sigma':int((abs(old)>sig).sum()),'candidate_gt_sigma':int((abs(new)>sig).sum()),'ratio_observed':float((yobs-obs[5,1])/span),'ratio_model_baseline':psum(np.array([r['baseline']['lower_ratio'] for r in res])),'ratio_model_candidate':psum(np.array([r['candidate']['lower_ratio'] for r in res]))}
 old=np.array([r['baseline']['upper_gap'] for r in res]);new=np.array([r['candidate']['upper_gap'] for r in res]);gain=np.maximum(old,0)-np.maximum(new,0);psummary['upper']={'baseline_gap_px':psum2(old),'candidate_gap_px':psum2(new),'gain_px':psum2(gain),'baseline_gt_margin':(old>up[:,2]).sum(axis=0).tolist(),'candidate_gt_margin':(new>up[:,2]).sum(axis=0).tolist(),'gain_gt_margin':(gain>up[:,2]).sum(axis=0).tolist()}
 out['panels'][name]={'summary':psummary,'cases':res}; print(name,json.dumps(psummary))
a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
