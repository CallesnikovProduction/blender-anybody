"""Connected physical mandibular fairing, not a shading-normal correction."""
from __future__ import annotations
import numpy as np, collections, json
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve

def edges(T):
 e=collections.defaultdict(list)
 for i,t in enumerate(T):
  for a,b in zip(t,np.roll(t,-1)):e[tuple(sorted((int(a),int(b))))].append(i)
 return e
def geom(P,T):
 v=P[T];n=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]);a=np.linalg.norm(n,axis=1);return a,n/np.maximum(a[:,None],1e-30)
def smooth(x):
 x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))
def skew(a):return np.array([[0.,-a[2],a[1]],[a[2],0.,-a[0]],[-a[1],a[0],0.]])
def theta(n,m):return float(np.rad2deg(np.arccos(np.clip(n@m,-1,1))))
def assess(P,T,D,E,target_edges,c):
 A,N=geom(P,T);B,U=geom(P+D,T);active=np.linalg.norm(D,axis=1)>1e-7;af=active[T].any(1);assert np.any(af);ll=np.array([v for v in E.values()if len(v)==2 and af[v].any()]);old=np.rad2deg(np.arccos(np.clip(np.sum(N[ll[:,0]]*N[ll[:,1]],axis=1),-1,1)));new=np.rad2deg(np.arccos(np.clip(np.sum(U[ll[:,0]]*U[ll[:,1]],axis=1),-1,1)));ratio=B/A;dot=np.sum(N*U,axis=1);ts=np.asarray([E[e]for e in target_edges]);aa=np.asarray([theta(N[i],N[j])for i,j in ts]);bb=np.asarray([theta(U[i],U[j])for i,j in ts]);ok=bool(min(ratio[af])>=c['area_min'] and max(ratio[af])<=c['area_max'] and min(dot[af])>=c['normal_dot_min'] and max(new-old)<=c['max_growth_deg'] and not np.any((new>90)&(old<=90)) and np.max(np.linalg.norm(D,axis=1))<=c['max_delta_mm']);return ok,{'moved':int(active.sum()),'affected_triangles':int(af.sum()),'max_delta_mm':float(np.max(np.linalg.norm(D,axis=1))),'component_max_mm':np.max(abs(D),axis=0).tolist(),'area_minmax':[float(min(ratio[af])),float(max(ratio[af]))],'normal_dot_min':float(min(dot[af])),'max_growth_deg':float(max(new-old)),'all_active_dihedral_p95_old_new':[float(np.percentile(old,95)),float(np.percentile(new,95))],'target_edges':[list(e)for e in target_edges],'target_angles_old_new_deg':list(zip(aa.tolist(),bb.tolist())),'target_p95_old_new':[float(np.percentile(aa,95)),float(np.percentile(bb,95))]}

def solve(P_m,T,M,locked_ids,seam_ids,config):
 c=config;P=np.asarray(P_m,float)*1000.;T=np.asarray(T,int);M=np.asarray(M,int);E=edges(T);n=len(P);seam=set(map(int,seam_ids));lip=np.unique(T[M!=0]);zlip=float(P[lip,2].min());zj=float(min(P[list(seam),2]));x0=float((P[lip,0].min()+P[lip,0].max())/2);span=zlip-zj;assert span>10
 A,N=geom(P,T);target=[]
 for e,v in E.items():
  if len(v)!=2 or not set(e)<=seam:continue
  z=P[list(e),2].mean();ang=theta(N[v[0]],N[v[1]])
  if z<zlip-c['target_below_lip_mm'] and ang>c['target_min_angle_deg']:target.append(e)
 assert len(target)>=6,target;target=set(target);target_v=np.unique(np.asarray(sorted(target)).ravel());lock=np.zeros(n,bool);lock[np.asarray(locked_ids,int)]=True;z=P[:,2];y=P[:,1];x=P[:,0]-x0
 lock|=(z<zj-c['underneck_extent_mm'])|(z>zlip+c['upper_extent_mm'])|(y>c['posterior_limit_mm']);assert not np.any(lock[target_v]),('target seam locked',target_v[lock[target_v]].tolist());free=np.flatnonzero(~lock)
 es=np.asarray(sorted(E),int);length=np.linalg.norm(P[es[:,0]]-P[es[:,1]],axis=1);assert np.all(length>1e-6);G=sparse.coo_matrix((np.r_[length,length],(np.r_[es[:,0],es[:,1]],np.r_[es[:,1],es[:,0]])),shape=(n,n)).tocsr();dl=dijkstra(G,indices=np.flatnonzero(lock),min_only=True);ds=dijkstra(G,indices=target_v,min_only=True);fade=smooth(dl/c['lock_collar_mm'])*smooth((c['seam_reach_mm']-ds)/c['seam_reach_mm']);fade[lock]=0.
 dual=np.zeros(n);vn=np.zeros_like(P)
 for k in range(3):np.add.at(dual,T[:,k],A/3);np.add.at(vn,T[:,k],N*A[:,None])
 vn/=np.maximum(np.linalg.norm(vn,axis=1)[:,None],1e-20);dist=dijkstra(G,indices=free,limit=c['mls_radius_mm']);mls=np.zeros_like(P);fit=[]
 for row,i in enumerate(free):
  dd=dist[row];ids=np.flatnonzero(np.isfinite(dd)&(dd>1e-6));normal=vn[i]
  if len(ids)<7 or fade[i]<1e-7:continue
  a=np.cross(normal,[0.,0.,1.]);a=np.cross(normal,[0.,1.,0.])if np.linalg.norm(a)<.25 else a;a/=np.linalg.norm(a);b=np.cross(normal,a);Q=P[ids]-P[i];u=Q@a/c['mls_radius_mm'];v=Q@b/c['mls_radius_mm'];h=Q@normal;X=np.c_[np.ones(len(ids)),u,v,u*u,u*v,v*v];w=dual[ids]*np.maximum(1-dd[ids]/c['mls_radius_mm'],0)**4*(1+4*dd[ids]/c['mls_radius_mm']);Xw=X*np.sqrt(w)[:,None];Yw=h*np.sqrt(w);H=Xw.T@Xw+np.diag([1e-9,.001,.001,.015,.015,.015])*max(1.,w.sum());cond=np.linalg.cond(H)
  if cond>c['mls_condition_max']:continue
  val=float(np.clip(np.linalg.solve(H,Xw.T@Yw)[0],-c['mls_cap_mm'],c['mls_cap_mm']));mls[i]=val*normal;fit.append(val)
 cp=P[list(target_v)];cy=float(np.min(cp[:,1]));cz=zj+c['lift_center_above_junction_mm'];g=np.exp(-.5*((x/c['lift_sigma_x_mm'])**2+((y-cy)/c['lift_sigma_y_mm'])**2+((z-cz)/c['lift_sigma_z_mm'])**2));want=mls*c['mls_strength'];want[:,2]+=span*c['lift_fraction']*g;want*=fade[:,None]
 q=1./np.maximum(length,c['min_edge_mm'])**2;ad=sparse.coo_matrix((np.r_[q,q],(np.r_[es[:,0],es[:,1]],np.r_[es[:,1],es[:,0]])),shape=(n,n)).tocsr();dg=np.asarray(ad.sum(1)).ravel();L=sparse.diags(1/np.maximum(dg,1e-12))@(sparse.diags(dg)-ad);Z=sparse.eye(n,format='csr')+c['first_order']*L.T@L+c['second_order']*(L@L).T@(L@L);U=np.zeros_like(P)
 for a in range(3):U[free,a]=spsolve(Z[free][:,free].tocsc(),want[free,a])
 U*=fade[:,None];U[lock]=0.;fm=np.full(n,-1,int);fm[free]=np.arange(len(free));eligible=[(e,v)for e,v in E.items()if len(v)==2 and np.any(~lock[T[v]])];R=sparse.kron(Z[free][:,free],sparse.eye(3),format='csr');hist=[]
 for step in range(c['iterations']):
  Q=P+U;AA,NN=geom(Q,T);rows=[];cols=[];vals=[];rhs=[];r0=0
  for e,(i,j)in eligible:
   old=theta(N[i],N[j]);cur=theta(NN[i],NN[j]);a1=NN[i]-NN[j];mag=np.linalg.norm(a1)
   if e in target:allowed=old*(1-c['seam_reduction_fraction']);weight=c['seam_weight']
   else:allowed=old+(c['growth_soft_deg']if old<10 else .4*c['growth_soft_deg']);weight=c['other_weight']
   if cur<=allowed or mag<1e-12:continue
   want=a1*(2*np.sin(np.deg2rad(max(allowed,0.))/2)/mag)-a1;scale=np.sqrt(weight*(1+min(2.,max(0.,cur-allowed)/8.)));rhs.extend(want*scale)
   for ti,sg in ((i,1.),(j,-1.)):
    a,b,d=Q[T[ti]];proj=(np.eye(3)-np.outer(NN[ti],NN[ti]))/AA[ti]
    for v,dr in zip(T[ti],(b-d,d-a,a-b)):
     if lock[v]:continue
     J=sg*proj@(-skew(dr))*fade[v]*scale
     for k in range(3):
      for l in range(3):rows.append(r0+k);cols.append(3*fm[v]+l);vals.append(J[k,l])
   r0+=3
  if not rhs:break
  JJ=sparse.coo_matrix((vals,(rows,cols)),shape=(r0,3*len(free))).tocsr();d=spsolve((R+JJ.T@JJ).tocsc(),JJ.T@np.asarray(rhs)).reshape(-1,3);d*=fade[free,None];m=np.linalg.norm(d,axis=1);d*=np.minimum(1.,c['step_cap_mm']/np.maximum(m,1e-15))[:,None];U[free]+=d;hist.append({'iteration':step,'active_normal_edges':r0//3,'max_step_mm':float(np.linalg.norm(d,axis=1).max())})
 U[lock]=0.;ok,m=assess(P,T,U,E,sorted(target),c);scale=1.
 if not ok:
  low,high=0.,1.
  for _ in range(18):
   mid=(low+high)*.5;q,_=assess(P,T,U*mid,E,sorted(target),c)
   if q:low=mid
   else:high=mid
  scale=.98*low;U*=scale;ok,m=assess(P,T,U,E,sorted(target),c)
 assert ok and m['target_p95_old_new'][0]-m['target_p95_old_new'][1]>=c['min_target_p95_gain_deg'],('seam curvature objective HOLD',m);assert not np.any(U[lock]);m.update({'quality_scale':scale,'locked_vertex_ids':np.flatnonzero(lock).tolist(),'lower_seam_count':len(target),'model_suboral_interval_mm':span,'vertical_prior_peak_mm':span*c['lift_fraction'],'mls_fit_count':len(fit),'mls_normal_mm_p5p50p95':np.percentile(fit,[5,50,95]).tolist(),'gradient_history':hist});return U/1000.,m
