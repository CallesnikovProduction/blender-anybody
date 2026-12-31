"""One causal repair of the coupled orbital chart: retain the exact true
physical seat and all actual legacy contact parents; reparameterize only
continuous exterior tissue. No aperture/gaze/pigment change."""
import numpy as np,sys,json,collections
from pathlib import Path
import scipy.sparse as sp
import scipy.sparse.linalg as sl
from scipy.sparse.csgraph import dijkstra
from joint_annulus import F,Shell,edges,unit,quality,face_contact,signed_gate
from seat_baseline import rings
from apply_joint_annulus import basal

def smooth(x):
 x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))
def solve(a,active,c,base,contact_lock):
 P=a[F+'__P']*1000.;T=a[F+'__T'];M=a[F+'__M'];n=len(P);folds={s:rings(a,s)for s in 'RL'};shells={s:Shell(active['Ocular outer envelope '+s+'__P'],active['Ocular outer envelope '+s+'__T'])for s in 'RL'};assert np.array_equal(active[F+'__P'],a[F+'__P'])
 E=edges(T);adj=collections.defaultdict(set)
 for x,y in E:adj[x].add(y);adj[y].add(x)
 # True physical legacy contact parents and all historical nonocular contact
 # records are immutable. Never move a waterline point or canthus.
 lparent=set(a[F+'__external_contact_parents'].tolist())
 for s,z in contact_lock.items():lparent.update(z['parents'])
 lock=set(T[list(lparent)].ravel());lock.update(T[M!=0].ravel())
 for r in ('Scalp • strand groom','Brows • strand groom'):lock.update(T[a[r+'__attr__d33_attach_triangle']].ravel())
 for R in folds.values():lock.update(R[:3].ravel());lock.update(R[:,[0,32]].ravel())
 # Protect actual legacy oral/basal/tip first-hit parent coordinates.
 sys.path.insert(0,str(Path(c['helper_path']).resolve()));import refine_native as N
 for j in range(c['expected_states']):
  q=(a[F+'__state_'+str(j)+'__P'],T,M,None);X=N.tree(q);ids={v[2]for v in N.witnesses({F:q},{F:X},c)+basal(X,M,c)if v is not None};lock.update(T[list(ids)].ravel().tolist())
 D=np.zeros_like(P);fixed=set(np.concatenate([v.ravel()for v in folds.values()]));support=[];report={'sides':{}}
 for s,R in folds.items():
  rr,r1,r2,ex,outer=R;j=np.arange(64);w=np.sin(j*np.pi/32)**2;protect=np.flatnonzero(np.isin(ex,list(lock))|np.isin(outer,list(lock)));d=np.min(np.minimum(abs(j[:,None]-protect),64-abs(j[:,None]-protect)),axis=1)if len(protect)else np.full(64,100.);w*=smooth(d/c['protected_station_fade_steps']);w[[0,32]]=0.
  up=j<32;O=P[outer].copy();O[:,1]-=np.where(up,c['upper_cushion_mm'],c['lower_cushion_mm'])*w;D[outer]=O-P[outer]
  A=P[rr];B=P[r1];ch=O-A;L=np.linalg.norm(ch,axis=1);direct=unit(ch);tan0=unit(A-B);tan0=unit(np.where((tan0*direct).sum(1)[:,None]>.1,tan0,direct));tan1=[]
  for k,i in enumerate(outer):
   jj=np.array(sorted(adj[i]-set(outer)-set(ex)),int);vec=P[jj]-P[i];v=unit(vec);wt=np.maximum(0.,v@direct[k]);x=unit((wt[:,None]*v).sum(0))if wt.sum()>0 else direct[k];tan1.append(x if x@direct[k]>.1 else direct[k])
  tan1=np.array(tan1);u=c['radial_ex_parameter'];Q=(2*u**3-3*u*u+1)*A+(u**3-2*u*u+u)*L[:,None]*c['inner_tangent_scale']*tan0+(-2*u**3+3*u*u)*O+(u**3-u*u)*L[:,None]*c['outer_tangent_scale']*tan1
  D[ex]=w[:,None]*(Q-P[ex]);D[R[:,[0,32]]]=0.;D[list(lock)]=0.;support.extend(outer.tolist());report['sides'][s]={'contact_protected_ex_stations':np.flatnonzero(np.isin(ex,list(lock))).tolist(),'protected_outer_stations':np.flatnonzero(np.isin(outer,list(lock))).tolist(),'rail_displacement_max_mm':float(np.linalg.norm(D[ex],axis=1).max()),'outer_cushion_max_mm':float(abs(D[outer,1]).max())}
 # Screened broad tissue continuation, preserving all exact old host/contact
 # parents and old inner ring coordinates. No new eyelid geometry below seat.
 ee=np.asarray(sorted(E));lens=np.linalg.norm(P[ee[:,0]]-P[ee[:,1]],axis=1);ii=np.r_[ee[:,0],ee[:,1]];jj=np.r_[ee[:,1],ee[:,0]];G=sp.csr_matrix((np.r_[lens,lens],(ii,jj)),shape=(n,n));dist=dijkstra(G,indices=support,min_only=True);free=np.array(sorted(set(np.flatnonzero(dist<c['outer_fade_mm']))-fixed-lock),int);W=sp.csr_matrix((np.r_[1/lens,1/lens],(ii,jj)),shape=(n,n));L=sp.diags(np.asarray(W.sum(1)).ravel())-W;D[free]=sl.spsolve(L[free][:,free]+c['screen']*sp.eye(len(free)),-(L[free]@D));assert not np.any(D[list(lock)])
 # Actual model-state quality across 33× all selected intermediate values.
 # For locked points, signed/winding proof is EXACT original coordinate
 # and exterior geometry, not numerical resampling. Outside changed ex/outer
 # use actual analytic winding at each distinct legacy pose.
 qs=[];ss=[];cts=[];moved=np.linalg.norm(D,axis=1)>1.e-10;used=np.unique(np.concatenate([R.ravel()for R in folds.values()]));memo={};memo_contact={}
 for j in range(c['expected_states']):
  p=a[F+'__state_'+str(j)+'__P']*1000.;bb={s:np.array(base[s]['state_distance_m'][j])*1000 for s in 'RL'}
  for v in c['test_values']:
   q=quality(p,T,D*v,folds,E,c);qs.append({'state':j,'value':v,'quality':q})
   sig=p[used].tobytes()+np.float64(v).tobytes()
   if sig not in memo:
    row={}
    for s,R in folds.items():
     assert np.array_equal((p+D*v)[R[:3]],p[R[:3]]);gap=[]
     for i in np.unique(R[3:]):gap.append(shells[s].sd(p[i]+D[i]*v,exact=True))
     row[s]={'inner_exact':True,'outer_gap_min_mm':float(min(gap)),'pass':bool(min(gap)>=c['outer_min_gap_mm'])}
    memo[sig]=row
   ss.append({'state':j,'value':v,'seat':memo[sig]})
   # Confirm true physical contact sets exactly, hence true intersection extent
   # exact for every old contact parent with immutable vertices.
   for s in 'RL':
    # Whole skin mesh may differ by N1/purse/A1 states; do not omit contacts.
    b0,L0=face_contact(p,T,shells[s]);b1,L1=face_contact(p+D*v,T,shells[s]);ids=set(L0)|set(L1);err=max([abs(L0[i]-L1[i])for i in ids]+[0.]);row={'state':j,'value':v,'side':s,'added_pairs':len(b1-b0),'lost_pairs':len(b0-b1),'extent_max_error_mm':err,'pass':bool(b0==b1 and err<=1.e-9)};cts.append(row)
 report.update({'max_move_mm':float(np.linalg.norm(D,axis=1).max()),'moved':int(moved.sum()),'locked_vertices':len(lock),'quality':qs,'seat':ss,'contact':cts,'mode':'exact_locked_inner_contact; real external soft orbital tissue only'});return D/1000.,folds,np.array(sorted(lock),int),report
