"""Score same-topology, evaluated native model arrays under immutable source camera groups.
No camera refit, no raw media; preserve original face ancestry in unified head only.
Raw private traces/cameras in arguments; outputs signed residual, missing rows, held ratios.
"""
from pathlib import Path
import argparse,sys,json,hashlib
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--fit-module',type=Path,required=True)
p.add_argument('--baseline',type=Path,required=True)
p.add_argument('--candidate',type=Path,required=True)
p.add_argument('--map',type=Path,required=True)
p.add_argument('--freeze',type=Path,required=True,nargs='+')
p.add_argument('--held',type=Path,required=False,help='optional external source annotations/uncertainty for supplementary source ratios')
p.add_argument('--out',type=Path,required=True)
a=p.parse_args();sys.path.insert(0,str(a.fit_module))
from fit_sequence import row_edge,project
B=np.load(a.baseline);C=np.load(a.candidate);P,Q,T=B['P'],C['P'],B['T']
assert np.array_equal(T,C['T']) and P.shape==Q.shape
M=json.loads(a.map.read_text())['apply_unified']['roles']['FaceFit and folded lid margins']
V=np.asarray(M['old_vertex_to_unified'],int);T=T[np.asarray(M['old_triangle_to_unified'],int)]
assert set(np.unique(T))==set(V)
supp=json.loads(a.held.read_text()) if a.held else {}
out={'schema':'frozen-groups-shape-screen-v1','baseline_sha256':hashlib.sha256(a.baseline.read_bytes()).hexdigest(),'candidate_sha256':hashlib.sha256(a.candidate.read_bytes()).hexdigest(),'face_vertices':len(V),'face_triangles':len(T),'screens':{}}
def stats(ar):
 ar=np.asarray(ar,float);z=ar[np.isfinite(ar)]
 return {'n':len(z),'min':float(np.min(z)),'median':float(np.median(z)),'max':float(np.max(z))} if len(z) else {'n':0}
def clean(x):
 if isinstance(x,float) and not np.isfinite(x):return None
 if isinstance(x,list):return [clean(y)for y in x]
 if isinstance(x,dict):return {k:clean(v)for k,v in x.items()}
 return x
for path in a.freeze:
 F=json.loads(path.read_text());screen={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'fit_uses':F.get('fit_uses'),'frames':{}};out['screens'][path.name]=screen
 for n,b in F['frames'].items():
  fam=(F['groups'][b['group']]['families'] if 'groups' in F else F['families'])
  frames=[];rows=[(*x['xy'],x['side']) for x in b['trace']];sig=np.asarray([x['sigma_px']for x in b['trace']]);nx=np.asarray([x['normal_visible'][0]for x in b['trace']]);ob=np.asarray([x[0]for x in rows])
  source=b.copy();source.update(supp.get(n,{}))
  hasratio='mouth' in source and 'held_chin' in source
  A=np.asarray([x if x is not None else [np.nan,np.nan] for x in b['anchors']],float);ok=np.isfinite(A[:4,0])
  if hasratio:
   # In original video user-approved four canthi as prior; independent sources use near eye chord,
   # all same within each source, not comparable as person dimensions.
   far=3 if source.get('axis')=='outer_canthi' and ok.all() else 1
   chord=A[far]-A[0];down=np.array([-chord[1],chord[0]])/np.linalg.norm(chord);E=A[:4][ok].mean(0);N=A[5];M=np.asarray(source['mouth']);Ch=np.asarray(source['held_chin']['xy'])
   sg=max(x for x in b['sigma_px'][:4]if x is not None);ms=source['mouth_sigma'];cs=source['held_chin']['sigma_px'];ns=b['sigma_px'][5]
   ratio_sigma=[sg+ns,ns+ms,sg+ms,cs+ms,cs+sg]
   def rmetric(e,n,m,c):return np.array([(n-e)@down,(m-n)@down,(m-e)@down,(c-m)@down,(c-e)@down])
   source_metric=rmetric(E,N,M,Ch)
  for f in fam:
   K=f['views'][n]
   if not K.get('admissible'):continue
   W=(K.get('size')or b.get('size')or F.get('image_size'))[0]
   def pr(X):
    u=project(X,np.asarray(K['R']),np.asarray(K['t']),K['f'],K['c'])
    if K['mirror']:u[:,0]=W-1-u[:,0]
    return u
   rec={'family_id':f['family_id'],'joint_admissible':f['acceptable_all']}
   for name,X in [('base',P),('candidate',Q)]:
    u=pr(X);edge=row_edge(u,T,rows);rec[name]=((edge-ob)*nx).tolist();bottom=u[V][np.argmax(u[V,1])];rec[name+'_bottom']=bottom.tolist()
    if hasratio:
     ids=V[np.asarray([1203,1235,835,803,4,2] if K['mirror'] else [803,835,1235,1203,4,2])]
     mouth=pr(((X[V[13]]+X[V[14]])/2)[None,:])[0]
     rec[name+'_ratio']=(rmetric(u[ids[:4]][ok].mean(0),u[ids[5]],mouth,bottom)-source_metric).tolist()
   frames.append(rec)
  if not frames:continue
  z={'trace':b['trace'],'cases':frames,'summary':{}}
  if hasratio:z['ratio_sigma_px']=ratio_sigma;z['ratio_source_px']=source_metric.tolist()
  for label,sel in [('joint',[x for x in frames if x['joint_admissible']]),('local',frames)]:
   if not sel:continue
   e0=np.asarray([x['base']for x in sel],float);e1=np.asarray([x['candidate']for x in sel],float);gain=np.abs(e0)-np.abs(e1);k0=np.isfinite(e0);k1=np.isfinite(e1);common=k0&k1
   row={'cases':len(sel),'valid_common':int(common.sum()),'lost':int((k0&~k1).sum()),'gained':int((k1&~k0).sum()),'base_abs_common':stats(abs(e0[common])),'candidate_abs_common':stats(abs(e1[common])),'gain':stats(gain[common]),'gain_beyond_sigma':int(np.sum(gain>sig)),'regression_beyond_sigma':int(np.sum(gain<-sig)),'row_median_gain':[stats(gain[:,i])for i in range(gain.shape[1])]}
   if hasratio:
    m0=np.asarray([x['base_ratio']for x in sel]);m1=np.asarray([x['candidate_ratio']for x in sel]);md=np.abs(m0)-np.abs(m1)
    row['held_ratios']={'base_median_px':np.median(m0,axis=0).tolist(),'candidate_median_px':np.median(m1,axis=0).tolist(),'gain_stats':[stats(md[:,i])for i in range(md.shape[1])],'gain_beyond_sigma':np.sum(md>ratio_sigma,axis=0).tolist(),'regression_beyond_sigma':np.sum(md<-np.asarray(ratio_sigma),axis=0).tolist()}
   z['summary'][label]=row
  screen['frames'][n]=z
  print(path.name,n,'joint',z['summary'].get('joint'),flush=True)
a.out.write_text(json.dumps(clean(out),indent=1,allow_nan=False)+'\n')
