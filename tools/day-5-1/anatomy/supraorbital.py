"""Constrained, native supraorbital volume reconstruction from continuous meridional fields."""
import numpy as np, json, argparse, collections
from pathlib import Path
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import dijkstra
F='FaceFit and folded lid margins'
def sm(x):
 x=np.clip(x,0.,1.);return x**3*(10-15*x+6*x*x)
def hump(t,a,p,b):return sm((t-a)/(p-a))*sm((b-t)/(b-p))
def edges(T):
 d=collections.defaultdict(list)
 for i,t in enumerate(T):
  for a,b in zip(t,np.roll(t,-1)):d[tuple(sorted((int(a),int(b))))].append(i)
 return d
def geom(P,T):
 Q=P[T];N=np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]);A=np.linalg.norm(N,axis=1);return A,N/A[:,None]
def angles(P,T,ep):
 _,N=geom(P,T);return np.degrees(np.arccos(np.clip((N[ep[:,0]]*N[ep[:,1]]).sum(1),-1,1)))
def quality(P,T,D,ep,c):
 Q=P[T];V=(P+D)[T];A,N=geom(P,T);B,X=geom(P+D,T)
 U=np.stack((Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]),axis=2);W=np.stack((V[:,1]-V[:,0],V[:,2]-V[:,0]),axis=2);G=U.transpose(0,2,1)@U;H=W.transpose(0,2,1)@W;K=np.linalg.inv(np.linalg.cholesky(G));sv=np.sqrt(np.maximum(0,np.linalg.eigvalsh(K@H@K.transpose(0,2,1))))
 a=angles(P,T,ep);b=angles(P+D,T,ep);r={'min_area':float(min(B/A)),'max_area':float(max(B/A)),'min_dot':float(min((N*X).sum(1))),'min_principal':float(sv.min()),'max_principal':float(sv.max()),'growth_deg':float(max(b-a)),'new_over90':int(sum((b>90)&(a<=90)))}
 r['pass']=bool(r['min_area']>=c['area_min'] and r['max_area']<=c['area_max'] and r['min_dot']>=c['normal_dot_min'] and r['min_principal']>=c['stretch_min'] and r['max_principal']<=c['stretch_max'] and r['growth_deg']<=c['max_growth_deg'] and r['new_over90']==0)
 return r
def condition(P,T,ep,D,target,free,B,c):
 d0=np.r_[target[free,1],target[free,2]];n=len(free);K=sp.eye(n,format='csr')+c['bend_weight']*(B.T@B);K=sp.block_diag((K,K),format='csr')
 base=angles(P,T,ep);_,N=geom(P,T);used=np.isin(T,free).any(1);fids=np.flatnonzero(used);eids=np.flatnonzero(used[ep].any(1));h=c['condition_step_mm']
 def vec(D):return np.r_[D[free,1],D[free,2]]
 def vals(Q):
  _,NN=geom(Q,T);return np.r_[angles(Q,T,ep[eids])-base[eids],np.degrees(np.arccos(np.clip((NN[fids]*N[fids]).sum(1),-1,1)))]
 limits=np.r_[np.full(len(eids),c['edge_condition_deg']),np.full(len(fids),c['normal_condition_deg'])];chosen=set()
 for it in range(c['condition_passes']):
  Q=P+D;v=vals(Q);chosen.update(np.flatnonzero(v>limits).tolist());ids=np.array(sorted(chosen));print('conditioning',it,len(ids),float(v[:len(eids)].max()),float(v[len(eids):].max()),flush=True)
  if not len(ids):break
  J=np.zeros((len(ids),2*n))
  for k,i in enumerate(free):
   for axis in (1,2):
    ii=np.flatnonzero(np.r_[np.isin(T[ep[eids]],i).any(axis=(1,2)),np.isin(T[fids],i).any(1)][ids])
    if not len(ii):continue
    q=Q.copy();q[i,axis]+=h;vp=vals(q)[ids[ii]];q[i,axis]-=2*h;vm=vals(q)[ids[ii]];J[ii,(axis-1)*n+k]=(vp-vm)/(2*h)
  w=c['condition_weight'];rhs=np.minimum(limits[ids],v[ids])-v[ids]+J@vec(D);H=K+(w*w)*sp.csr_matrix(J.T@J);u=spsolve(H,d0+w*w*(J.T@rhs));D[free,1]=u[:n];D[free,2]=u[n:]
 return D
def solve(native,old,seat,contact,c):
 P=native[F+'__P']*1000;T=native[F+'__T'];M=native[F+'__M'];n=len(P)
 assert np.array_equal(native[F+'__P'],old[F+'__P']) and np.array_equal(T,old[F+'__T']) and np.array_equal(M,old[F+'__M']) and np.array_equal(native['keys'],old[F+'__keys'])
 E=edges(T);ee=np.asarray(sorted(E));ep=np.array([E[tuple(e)]for e in ee if len(E[tuple(e)])==2]);lock=set(T[M!=0].ravel())|set(T[old[F+'__external_contact_parents']].ravel())
 lock.update(T[native['host__Scalp • strand groom']].ravel());lock.update(T[native['host__Lashes • strand groom']].ravel())
 for side in 'RL':
  lock.update(np.array(seat[side]['rings']).ravel());lock.update(T[contact[side]['parents']].ravel())
 for e in E:
  if len(E[e])==1:lock.update(e)
 L=np.array(sorted(lock),int);x,y,z=P.T;target=np.zeros_like(P);support=np.zeros(n);mer={}
 for s,sign in [('R',-1),('L',1)]:
  rim=np.asarray(seat[s]['rings'])[0,:33];q=P[rim];o=np.argsort(sign*q[:,0]);u0=sign*q[o,0];z0=q[o,2];lo,hi=u0[0],u0[-1];mid=(lo+hi)/2;half=(hi-lo)/2;u=(sign*x-mid)/half;h=z-np.interp(sign*x,u0,z0)
  horizontal=sm((u+c['horizontal_support'])/c['horizontal_fade'])*sm((c['horizontal_support']-u)/c['horizontal_fade']);anterior=sm((c['posterior_limit_mm']-y)/c['depth_fade_mm']);w=horizontal*anterior*sm((h-c['vertical_domain_mm'][0])/c['vertical_fade_mm'])*sm((c['vertical_domain_mm'][1]-h)/c['vertical_fade_mm']);hood=hump(h,*c['hood_mm']);pret=hump(h,*c['transition_mm'])
  target[:,1]+=w*(-c['hood_forward_mm']*hood+c['transition_back_mm']*pret);target[:,2]+=w*(-c['hood_down_mm']*hood);support=np.maximum(support,w);mer[s]={'rim_chord_x_mm':[float(lo),float(hi)],'center_rim_z_mm':float(np.interp(mid,u0,z0))}
 lens=np.linalg.norm(P[ee[:,1]]-P[ee[:,0]],axis=1);assert min(lens)>0;ii=np.r_[ee[:,0],ee[:,1]];jj=np.r_[ee[:,1],ee[:,0]];G=sp.csr_matrix((np.r_[lens,lens],(ii,jj)),shape=(n,n));dist=dijkstra(G,indices=L,min_only=True);target*=sm(dist/c['lock_fade_mm'])[:,None];free=np.flatnonzero((support>1e-8)&~np.isin(np.arange(n),L));assert len(free)>0
 W=sp.csr_matrix((np.r_[1/lens,1/lens],(ii,jj)),shape=(n,n));A=sp.eye(n)-sp.diags(1/np.maximum(np.asarray(W.sum(1)).ravel(),1e-12))@W;B=A[:,free];D=np.zeros_like(P);D[free]=spsolve(sp.eye(len(free),format='csr')+c['bend_weight']*(B.T@B),target[free]);assert not np.any(D[L]);D=condition(P,T,ep,D,target,free,B,c)
 states=[old[F+'__state_'+str(k)+'__P']*1000 for k in range(c['expected_states'])];unique={p.tobytes():p for p in states};scales=[]
 for scale in c['trust_scales']:
  V=D*scale;qq=[quality(p,T,V*v,ep,c)for p in unique.values()for v in c['test_values']];row={'scale':scale,'max_move_mm':float(np.linalg.norm(V,axis=1).max()),'max_forward_mm':float(max(-V[:,1])),'pass':all(q['pass'] for q in qq),'quality':{k:(max(q[k]for q in qq)if k in ('max_area','max_principal','growth_deg','new_over90')else min(q[k]for q in qq))for k in qq[0]if k!='pass'}};scales.append(row)
  if row['pass'] and row['max_forward_mm']>=c['minimum_useful_forward_mm']:D=V;break
 else:return None,L,{'decision':'HOLD','scales':scales,'meridians':mer}
 host={r:np.unique(native['host__'+r])for r in ('Scalp • strand groom','Brows • strand groom','Lashes • strand groom')};report={'decision':'MODEL_PASS','scales':scales,'meridians':mer,'unique_legacy_states':len(unique),'max_move_mm':float(np.linalg.norm(D,axis=1).max()),'max_xyz_mm':np.abs(D).max(0).tolist(),'moved_gt_0p05mm':int(np.count_nonzero(np.linalg.norm(D,axis=1)>.05)),'locked':len(L),'moved_host_parents':{r:host[r][np.any(D[T[host[r]]]!=0,axis=(1,2))].tolist() for r in host},'max_hood_forward_mm':float(-D[:,1].min())};assert not report['moved_host_parents']['Scalp • strand groom'] and not report['moved_host_parents']['Lashes • strand groom'];return D/1000,L,report
def main():
 p=argparse.ArgumentParser()
 for k in ('native','old','seat','contact','config','out','report'):p.add_argument('--'+k,required=True)
 a=p.parse_args();c=json.load(open(a.config));D,L,r=solve(np.load(a.native),np.load(a.old),json.load(open(a.seat)),json.load(open(a.contact)),c);Path(a.report).write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
 if D is not None:np.savez_compressed(a.out,delta=D,locked=L)
if __name__=='__main__':main()
