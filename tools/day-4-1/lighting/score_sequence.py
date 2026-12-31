"""Score explicit native mesh against all frozen admissible video cameras, no refit.
Source coordinates are private JSON inputs; aggregate by frame and designated group.
Signed row-normal error >0 = model outside visible skin. Not personal dimensions.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from fit_sequence import row_edge,project

def main():
 p=argparse.ArgumentParser();p.add_argument('--mesh',type=Path,required=True);p.add_argument('--freeze',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();m=np.load(a.mesh);v=m['v0'];tri=m['t0'];F=json.loads(a.freeze.read_text());W,H=F['image_size'];out={'schema':'frozen-video-score-v1','mesh_sha256':hashlib.sha256(a.mesh.read_bytes()).hexdigest(),'freeze_sha256':hashlib.sha256(a.freeze.read_bytes()).hexdigest(),'camera_count':sum(z['acceptable_all'] for z in F['families']),'frames':{}}
 for n,b in F['frames'].items():
  tr=b['trace'];rows=[(*x['xy'],x['side']) for x in tr];obs=np.asarray([x[0] for x in rows]);ns=np.asarray([x['normal_visible'][0] for x in tr]);sig=np.asarray([x['sigma_px'] for x in tr]); cases=[]
  for f in F['families']:
   if not f['acceptable_all']:continue
   K=f['views'][n]; R=np.asarray(K['R']);t=np.asarray(K['t']);u=project(v,R,t,K['f'],K['c']);u[:,0]=W-1-u[:,0] if K['mirror'] else u[:,0];edge=row_edge(u,tri,rows);base=np.asarray(K['signed_normal_px'],float);new=(edge-obs)*ns;benefit=np.abs(base)-np.abs(new);cases.append({'family_id':f['family_id'],'baseline_signed_normal_px':base.tolist(),'candidate_signed_normal_px':new.tolist(),'absolute_residual_benefit_px':benefit.tolist(),'normalized_benefit':(benefit/sig).tolist()})
  if not cases:continue
  gain=np.asarray([x['absolute_residual_benefit_px'] for x in cases]);base=np.asarray([x['baseline_signed_normal_px'] for x in cases]);new=np.asarray([x['candidate_signed_normal_px'] for x in cases])
  out['frames'][n]={'group':b['group'],'trace':tr,'cases':cases,'summary':{'median_gain_px':np.nanmedian(gain,axis=0).tolist(),'worst_gain_px':np.nanmin(gain,axis=0).tolist(),'best_gain_px':np.nanmax(gain,axis=0).tolist(),'gain_beyond_sigma_count':np.sum(gain>sig,axis=0).tolist(),'regression_beyond_sigma_count':np.sum(gain<-sig,axis=0).tolist(),'gain_directional_count':np.sum(gain>.1,axis=0).tolist(),'regression_directional_count':np.sum(gain<-.1,axis=0).tolist(),'still_outside_sigma_count':np.sum(new>sig,axis=0).tolist(),'overcorrected_inside_sigma_count':np.sum(new<-sig,axis=0).tolist()}}
 def clean(v):
  if isinstance(v,float) and not np.isfinite(v):return None
  if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
  if isinstance(v,list):return [clean(x) for x in v]
  return v
 a.out.write_text(json.dumps(clean(out),indent=1,allow_nan=False)+'\n')
 print('camera_count',out['camera_count']);print('frames',len(out['frames'])); print('max absolute gain px',max(np.nanmax(np.abs(x['absolute_residual_benefit_px'])) for y in out['frames'].values() for x in y['cases']))
if __name__=='__main__':main()
