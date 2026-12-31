"""One native coupled shell-normal orbital seat and soft tissue chart.
Station frame transports the complete folded cross section. True exterior
signed distances constrain all inherited poses; no frontal Y-slide or optical
pigment change. Caller supplies model-native data and fixed runtime limits.
"""
import numpy as np,collections,json,sys
from pathlib import Path
import scipy.sparse as sp
import scipy.sparse.linalg as sl
from scipy.sparse.csgraph import dijkstra
from scipy.optimize import least_squares
from mathutils.bvhtree import BVHTree
from seat_baseline import F,rings,winding

def unit(p):
 return p/np.maximum(np.linalg.norm(p,axis=-1,keepdims=True),1.e-15)
def edges(T):
 E=collections.defaultdict(list)
 for i,t in enumerate(T):
  for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append(i)
 return E
def normals(P,T):
 v=P[T];N=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]);q=np.zeros_like(P)
 for j in range(3):np.add.at(q,T[:,j],N)
 return unit(q)
def bary(q,t):
 a,b,c=t;u=b-a;v=c-a;w=q-a;uu=u@u;vv=v@v;uv=u@v;w0=w@u;w1=w@v;d=uu*vv-uv*uv;x=(w0*vv-w1*uv)/d;y=(w1*uu-w0*uv)/d;return np.array([1-x-y,x,y])
class Shell:
 def __init__(self,P,T):
  self.P=P;self.T=T;self.Q=P[T];self.b=BVHTree.FromPolygons(P.tolist(),T.tolist(),all_triangles=True);self.N=normals(P,T)
 def hit(self,p):
  q,n,i,d=self.b.find_nearest(tuple(np.asarray(p)*.001));q=np.array(q)*1000.;n=np.array(n);p=np.asarray(p);dist=float(d)*1000.;sg=np.sign((p-q)@n);sn=unit(bary(q,self.Q[i]*1000.)@self.N[self.T[i]]);return q,n,sn,sg*dist
 def sd(self,p,exact=False):
  q,n,s,d=self.hit(p)
  if exact:
   w=winding(np.asarray(p)*.001,self.Q);assert abs(w)<.10 or abs(w)>.90,('ambiguous exterior winding',w);d=abs(d)*(-1 if abs(w)>.5 else 1)
  return d
 def shift_anchor(self,p,dz):
  q,n,s,d=self.hit(p);z=np.array([0.,0.,1.]);t=z-(s@z)*s;v=t*dz/max(.38,t[2]);q1,n1,s1,_=self.hit(q+v)
  # Proper local frame rotation, derived from true exterior geometry, not a
  # shader normal. The full station cross-section follows one frame.
  u=np.cross(s,s1);cc=np.clip(s@s1,-1,1);K=np.array([[0,-u[2],u[1]],[u[2],0,-u[0]],[-u[1],u[0],0]])
  R=np.eye(3)+K+K@K/max(1e-10,1+cc);assert np.linalg.det(R)>.999
  return q,q1,R
def quality(P,T,D,folds,E,c):
 Q=P[T];V=(P+D)[T];N=np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]);X=np.cross(V[:,1]-V[:,0],V[:,2]-V[:,0]);a=np.linalg.norm(N,axis=1);b=np.linalg.norm(X,axis=1);N/=a[:,None];X/=b[:,None];ar=b/a;dot=(N*X).sum(1);u=np.stack((Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]),axis=2);v=np.stack((V[:,1]-V[:,0],V[:,2]-V[:,0]),axis=2);G=np.einsum('...ki,...kj->...ij',u,u);G1=np.einsum('...ki,...kj->...ij',v,v);C=np.linalg.inv(np.linalg.cholesky(G));sv=np.sqrt(np.maximum(0,np.linalg.eigvalsh(C@G1@np.swapaxes(C,-1,-2))));ee=[e for e,z in E.items()if len(z)==2];ep=np.array([E[e]for e in ee]);ang=lambda n:np.degrees(np.arccos(np.clip((n[ep[:,0]]*n[ep[:,1]]).sum(1),-1,1)));o=ang(N);q=ang(X)
 ann=set(np.concatenate([v[:4].ravel()for v in folds.values()]));at=np.array([bool(set(t)&ann)for t in T]);aff=(np.linalg.norm(D,axis=1)>1.e-10)[T].any(1);out={}
 for k,m in [('ann',aff&at),('outer',aff&~at)]:
  out[k]={'area':[float(ar[m].min()),float(ar[m].max())],'dot':float(dot[m].min()),'principal':[float(sv[m].min()),float(sv[m].max())]}
 out['new_over90']=[{'edge':list(ee[i]),'old':float(o[i]),'new':float(q[i])}for i in np.flatnonzero((q>90)&(o<=90))]
 out['outside_growth_deg']=float(max((q-o)[~at[ep].any(1)]));out['rail']={}
 for s,r in folds.items():
  g=set(r[3]);ids=np.array([i for i,e in enumerate(ee)if set(e)<=g]);out['rail'][s]=[float(np.percentile(o[ids],95)),float(np.percentile(q[ids],95)),float(q[ids].max())]
 return out
def contact_extent(A,B):
 # Exact piecewise planar triangle/triangle intersection segment along plane
 # intersection line. Degenerate/coplanar tangency is zero-length.
 n=np.cross(A[1]-A[0],A[2]-A[0]);n/=np.linalg.norm(n);m=np.cross(B[1]-B[0],B[2]-B[0]);m/=np.linalg.norm(m);da=(A-B[0])@m;db=(B-A[0])@n;d=np.cross(n,m);L=np.linalg.norm(d)
 if L<1.e-12:return 0.
 d/=L
 def cut(t,h):
  q=[]
  for i,j in [(0,1),(1,2),(2,0)]:
   if abs(h[i])<=1.e-12:q.append(t[i])
   if h[i]*h[j]<0:q.append(t[i]+(t[j]-t[i])*(-h[i]/(h[j]-h[i])))
  if len(q)<2:return None
  q=(np.array(q)-A[0])@d;return q.min(),q.max()
 c0,c1=cut(A,da),cut(B,db)
 return 0. if c0 is None or c1 is None else float(max(0.,min(c0[1],c1[1])-max(c0[0],c1[0])))
def face_contact(P,T,shell):
 b=BVHTree.FromPolygons((P*.001).tolist(),T.tolist(),all_triangles=True);pairs=set(b.overlap(shell.b));L=collections.defaultdict(float)
 for i,j in pairs:
  L[i]+=contact_extent(P[T[i]],shell.Q[j]*1000.)
 return pairs,L
def signed_gate(P,D,folds,shells,baseline,c,exact=False):
 out={}
 for s,R in folds.items():
  ids=R.ravel();b=np.asarray(baseline[s]);U=np.unique(ids);V=P+D;d={int(i):shells[s].sd(V[i],exact)for i in U};new=np.array([[d[int(i)]for i in r]for r in R]);diff=abs(new-b);m=np.ones((3,64),bool);m[:,[0,32]]=False;old=b[:3];now=new[:3];bad=(diff[:3]>c['station_max_drift_mm'])&m;sign=(abs(old)>c['robust_sign_mm'])&(old*now<=0)&m;g=b[2]<-c['robust_sign_mm'];g[[0,32]]=False;neg=(now[2]>-np.minimum(c['negative_floor_mm'],.35*abs(old[2])))&g
  cross=0.;crossbad=[]
  for j in (0,1):
   ok=(old[j]*old[j+1]<0)&(abs(old[j])>c['robust_sign_mm'])&(abs(old[j+1])>c['robust_sign_mm']);ok[[0,32]]=False
   u=np.divide(old[j],old[j]-old[j+1],out=np.zeros(64),where=ok);v=np.divide(now[j],now[j]-now[j+1],out=np.zeros(64),where=ok);cross=max(cross,float(max(abs(u-v))));crossbad.extend(np.flatnonzero(ok&(abs(u-v)>c['cross_parameter_max'])).tolist())
  out[s]={'max_drift_mm':float(diff[:3].max()),'robust_sign_fail':np.argwhere(sign).tolist(),'drift_fail':np.argwhere(bad).tolist(),'r2_fail':np.flatnonzero(neg).tolist(),'exterior_min_mm':float(new[3:].min()),'cross_parameter_max':cross,'cross_bad':crossbad,'pass':bool(not bad.any()and not sign.any()and not neg.any()and new[3:].min()>=c['outer_min_gap_mm'] and not crossbad)}
 return out

def solve(a,active,c,base):
 P=a[F+'__P']*1000.;T=a[F+'__T'];M=a[F+'__M'];n=len(P);assert np.array_equal(active[F+'__P'],a[F+'__P']);folds={s:rings(a,s)for s in 'RL'};shells={s:Shell(active['Ocular outer envelope '+s+'__P'],active['Ocular outer envelope '+s+'__T'])for s in 'RL'}
 D=np.zeros_like(P);E=edges(T);adj=collections.defaultdict(set)
 for x,y in E:adj[x].add(y);adj[y].add(x)
 # External nonfold hosts never move. Lash host movement is explicit.
 lock=set(T[M!=0].ravel())
 for r in ('Scalp • strand groom','Brows • strand groom'):lock.update(T[a[r+'__attr__d33_attach_triangle']].ravel())
 allrings=set(np.concatenate([r.ravel()for r in folds.values()]));assert not lock&allrings;fixed=allrings.copy();support=[];report={'sides':{}}
 unique=[];seen=set();ring_ids=np.unique(list(allrings))
 for k in range(c['expected_states']):
  q=a[F+'__state_'+str(k)+'__P']*1000.;sig=q[ring_ids].tobytes()
  if sig not in seen:seen.add(sig);unique.append((k,q))
 active_idx=next(k for k,q in unique if np.array_equal(q[ring_ids],P[ring_ids]))
 for s,R in folds.items():
  shell=shells[s];rr,r1,r2,ex,outer=R;C=active['Ocular outer envelope '+s+'__P'];oldco=a['Corneal shell '+s+'__P'];cx=(oldco[:,0].min()+oldco[:,0].max())*500.;n0=np.arange(64);w=np.sin(n0*np.pi/32)**2;wi=np.exp(-.5*((P[rr,0]-cx)/c['iris_falloff_mm'])**4);up=n0<32
  dz=np.where(up,1.,-1.)*(np.where(up,c['upper_open_mm'],c['lower_open_mm'])*wi-c['wing_close_mm']*(1-wi))*w;dz[[0,32]]=0.
  for j in range(64):
   if j in (0,32):continue
   ids=R[:3,j];q0,q1,rot=shell.shift_anchor(P[rr[j]],dz[j]);nom=q1+(P[ids]-q0)@rot.T;goal=nom-P[ids];oldstates=[q[ids]for _,q in unique];sd0=np.array([np.array(base[s]['state_distance_m'][k])[:3,j]*1000 for k,_ in unique]);start=goal.ravel();ref=goal[1:]-goal[:-1]
   # One joint three-ring station solve. The local proper frame remains the
   # geometric objective, while all inherited pose distances constrain it.
   def residual(v):
    B=v.reshape(3,3);r=[(B-goal).ravel(),c['cross_section_weight']*((B[1:]-B[:-1])-ref).ravel(),np.array([c['aperture_z_weight']*(B[0,2]-dz[j])])]
    sgn=np.array([[shell.sd(p+d)for p,d in zip(q,B)]for q in oldstates]);r.append(c['signed_station_weight']*(sgn-sd0).ravel());return np.concatenate(r)
   fit=least_squares(residual,start,bounds=(np.full(9,-c['station_displacement_limit_mm']),np.full(9,c['station_displacement_limit_mm'])),diff_step=c['least_squares_diff_step'],max_nfev=c['station_max_nfev'],ftol=1.e-6,gtol=1.e-6,xtol=1.e-6);D[ids]=fit.x.reshape(3,3)
  # A physically sampled cubic radial cross section from transported rim to
  # adjacent broad orbital skin, tangent to the new fold and neighboring
  # outside tissue. Not a second independent frontal depth field.
  O=P[outer]+c['outer_follow']*D[rr];pad=np.where(up,c['upper_cushion_mm'],c['lower_cushion_mm'])*w;O[:,1]-=pad;D[outer]=O-P[outer]
  A=P[rr]+D[rr];B=P[r1]+D[r1];ch=O-A;L=np.linalg.norm(ch,axis=1);direct=unit(ch);tan0=unit(A-B);tan0=unit(np.where((tan0*direct).sum(1)[:,None]>.1,tan0,direct));tan1=[]
  for j,i in enumerate(outer):
   jj=np.array(sorted(adj[i]-set(outer)-set(ex)),int);vec=P[jj]-P[i];v=unit(vec);wt=np.maximum(0.,v@direct[j]);x=unit((wt[:,None]*v).sum(0))if wt.sum()>0 else direct[j];tan1.append(x if x@direct[j]>.1 else direct[j])
  tan1=np.array(tan1);u=c['radial_ex_parameter'];Q=(2*u**3-3*u*u+1)*A+(u**3-2*u*u+u)*L[:,None]*c['inner_tangent_scale']*tan0+(-2*u**3+3*u*u)*O+(u**3-u*u)*L[:,None]*c['outer_tangent_scale']*tan1
  D[ex]=D[rr]+w[:,None]*(Q-P[ex]-D[rr]);D[R[:,[0,32]]]=0.;support.extend(outer.tolist())
  report['sides'][s]={'planned_dz_mm':[float(dz.min()),float(dz.max())],'actual_rim_dz_mm':[float(D[rr,2].min()),float(D[rr,2].max())]}
 # Screened harmonic common soft-tissue continuation over the actual graph,
 # with exact zero Dirichlet around protected carrier and host triangles.
 ee=np.asarray(sorted(E));lens=np.linalg.norm(P[ee[:,0]]-P[ee[:,1]],axis=1);ii=np.r_[ee[:,0],ee[:,1]];jj=np.r_[ee[:,1],ee[:,0]];G=sp.csr_matrix((np.r_[lens,lens],(ii,jj)),shape=(n,n));dist=dijkstra(G,indices=support,min_only=True);free=np.array(sorted(set(np.flatnonzero(dist<c['outer_fade_mm']))-fixed-lock),int);W=sp.csr_matrix((np.r_[1/lens,1/lens],(ii,jj)),shape=(n,n));L=sp.diags(np.asarray(W.sum(1)).ravel())-W;D[free]=sl.spsolve(L[free][:,free]+c['screen']*sp.eye(len(free)),-L[free]@D);assert not np.any(D[list(lock)])
 # Native numerical preflight across distinct eye legacy states and
 # interpolated amplitudes, exact solid-angle sign at every unique station.
 quality_rows=[];seatrows=[];contactrows=[];allowed={s:{i for i,t in enumerate(T)if set(t)<=set(R[:3].ravel())}for s,R in folds.items()}
 for k,q in unique:
  bb={s:np.array(base[s]['state_distance_m'][k])*1000 for s in 'RL'}
  basecontact={s:face_contact(q,T,shells[s])for s in 'RL'}
  for v in c['test_values']:
   V=D*v;qq=quality(q,T,V,folds,E,c);ss=signed_gate(q,V,folds,shells,bb,c,exact=True);quality_rows.append({'state':k,'value':v,'quality':qq});seatrows.append({'state':k,'value':v,'seat':ss})
   rows={}
   for s in 'RL':
    pairs0,L0=basecontact[s];pairs1,L1=face_contact(q+V,T,shells[s]);badoutside=[(i,j)for i,j in pairs0^pairs1 if i not in allowed[s]];allp=set(L0)|set(L1);bad0=[int(i)for i in allp if abs(L1[i]-L0[i])>max(c['contact_parent_abs_mm'],c['contact_parent_fraction']*L0[i])];bad1=[int(i)for i in allp if (L0[i]>c['robust_parent_length_mm'])!=(L1[i]>c['robust_parent_length_mm'])];tot0=sum(L0.values());tot1=sum(L1.values());rows[s]={'outside_fail':len(badoutside),'local_extent_fail':bad0,'robust_gain_loss':bad1,'total_before_after_mm':[tot0,tot1],'total_fraction_change':abs(tot1-tot0)/max(tot0,1.e-10)}
   contactrows.append({'state':k,'value':v,'contact':rows})
 report.update({'max_move_mm':float(np.linalg.norm(D,axis=1).max()),'moved':int(np.count_nonzero(np.linalg.norm(D,axis=1)>1.e-6)),'locked_hosts':len(lock),'quality':quality_rows,'seat':seatrows,'contact':contactrows});return D/1000.,folds,report
