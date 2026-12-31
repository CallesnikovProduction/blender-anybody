import numpy as np, collections
import scipy.sparse as sp
import scipy.sparse.linalg as sl
import scipy.sparse.csgraph as cg
F='FaceFit and folded lid margins'
def adjacency(T):
 E=collections.defaultdict(set);ed=collections.defaultdict(list)
 for i,row in enumerate(T):
  for x,y in zip(row,np.roll(row,-1)):E[x].add(y);E[y].add(x);ed[tuple(sorted((x,y)))].append(i)
 return E,ed
def match(E,r,others):
 other=set(others);q={j:next(iter(E[i]&other))for j,i in enumerate(r)if len(E[i]&other)==1};used=set(q.values())
 for j,i in enumerate(r):
  if j not in q:
   s=E[i]&other-used;assert len(s)==1;q[j]=next(iter(s))
 v=np.array([q[j]for j in range(len(r))]);assert len(set(v))==len(r);return v
def hit(P,T,xz):
 Q=P[T];A=Q[:,0][:,[0,2]];U=Q[:,1][:,[0,2]]-A;V=Q[:,2][:,[0,2]]-A;den=U[:,0]*V[:,1]-U[:,1]*V[:,0];valid=abs(den)>1.e-10;lo=Q[:,:,[0,2]].min(1)-1.e-7;hi=Q[:,:,[0,2]].max(1)+1.e-7;y=[]
 for x in np.asarray(xz):
  m=valid&np.all((x>=lo)&(x<=hi),1);i=np.flatnonzero(m);D=x-A[i];u=(D[:,0]*V[i,1]-D[:,1]*V[i,0])/den[i];v=(U[i,0]*D[:,1]-U[i,1]*D[:,0])/den[i];m2=(u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7);i=i[m2];u=u[m2];v=v[m2];yy=Q[i,0,1]+u*(Q[i,1,1]-Q[i,0,1])+v*(Q[i,2,1]-Q[i,0,1]);y.append(np.min(yy)if len(yy)else np.nan)
 return np.array(y)
def shell(a,side):
 sc='Scleral volume '+side;co='Corneal shell '+side;S=a[sc+'__P']*1000;ST=a[sc+'__T'];C=a[co+'__P']*1000;CT=a[co+'__T'][a[co+'__M']==0];return np.vstack([S,C]),np.vstack([ST,CT+len(S)]),(C[:,0].min()+C[:,0].max())/2
def quality(p,Q,T,D,ed,folds):
 t0=p[T];t1=Q[T];n0=np.cross(t0[:,1]-t0[:,0],t0[:,2]-t0[:,0]);n1=np.cross(t1[:,1]-t1[:,0],t1[:,2]-t1[:,0]);a0=np.linalg.norm(n0,axis=1);a1=np.linalg.norm(n1,axis=1);assert a1.min()>1.e-9;n0/=a0[:,None];n1/=a1[:,None];ar=a1/a0;dot=(n0*n1).sum(1);E0=np.asarray([v for v in ed.values()if len(v)==2]);e0=[e for e,v in ed.items()if len(v)==2];ang=lambda nn:np.degrees(np.arccos(np.clip((nn[E0[:,0]]*nn[E0[:,1]]).sum(1),-1,1)));o=ang(n0);q=ang(n1)
 ann=set(np.concatenate([np.r_[r,r1,r2,e]for r,r1,r2,e,u in folds.values()]));anntri=np.array([bool(set(t)&ann)for t in T]);affected=(np.linalg.norm(D,axis=1)>1.e-8)[T].any(1);u=np.stack((t0[:,1]-t0[:,0],t0[:,2]-t0[:,0]),axis=2);v=np.stack((t1[:,1]-t1[:,0],t1[:,2]-t1[:,0]),axis=2);G0=np.einsum('...ki,...kj->...ij',u,u);G1=np.einsum('...ki,...kj->...ij',v,v);C0=np.linalg.inv(np.linalg.cholesky(G0));sv=np.sqrt(np.maximum(0,np.linalg.eigvalsh(C0@G1@np.swapaxes(C0,-1,-2))));out={}
 for name,m in [('ann',affected&anntri),('outer',affected&~anntri)]:out[name]={'area':[float(ar[m].min()),float(ar[m].max())],'min_dot':float(dot[m].min()),'principal':[float(sv[m].min()),float(sv[m].max())]}
 ids=np.flatnonzero((q>90)&(o<=90));out['new_over90']=[{'edge':list(map(int,e0[i])),'faces':E0[i].tolist(),'old':float(o[i]),'new':float(q[i])}for i in ids];out['outside_growth']=float(np.max((q-o)[~anntri[E0].any(1)]));out['rings']={}
 for side,(r,r1,r2,e,u) in folds.items():
  out['rings'][side]={}
  for name,g in [('rim',r),('ring1',r1),('ex',e),('outer',u)]:
   s=set(g);ids=np.array([i for i,ee in enumerate(e0)if set(ee)<=s]);out['rings'][side][name]=[float(np.percentile(o[ids],95)),float(np.percentile(q[ids],95)),float(q[ids].max())]
 return out
def solve(a,c):
 P=a[F+'__P']*1000;T=a[F+'__T'];M=a[F+'__M'];n=len(P);G=lambda n:np.flatnonzero(a[F+'__group__'+n]>0);E,ed=adjacency(T);host=set()
 for r in ('Brows • strand groom','Scalp • strand groom'):host|=set(T[a[r+'__attr__d33_attach_triangle']].ravel())
 lock=host|set(T[M!=0].ravel());D=np.zeros_like(P);outer_all=[];fixed=set();folds={};report={'sides':{}}
 for side in 'RL':
  Q,QT,cx=shell(a,side);rr=G('E24 '+side+' | rim');r1u=G('E24 '+side+' | upper_ring1');r2u=G('E24 '+side+' | upper_ring2');r1l=G('E24 '+side+' | lower_ring1');r2l=G('E24 '+side+' | lower_ring2');assert len(rr)==64 and len(r1u)==len(r2u)==len(r1l)==len(r2l)==31;r1=np.r_[rr[0],r1u,rr[32],r1l];r2=np.r_[rr[0],r2u,rr[32],r2l];ex=match(E,rr,G('E24 '+side+' | first_exterior'));ou=match(E,ex,set.union(*(E[i]-set(ex)-set(rr)for i in ex)));assert not(set(np.r_[rr,r1,r2,ex,ou])&lock)
  w=np.sin(np.arange(64)*np.pi/32)**2;wi=np.exp(-.5*((P[rr,0]-cx)/c['iris_falloff_mm'])**4);up=np.arange(64)<32;dz=np.where(up,1.,-1.)*(np.where(up,c['upper_open_mm'],c['lower_open_mm'])*wi-c['wing_close_mm']*(1-wi))*w
  for taper in c.get("station_depth_tapers",[]):
   if taper["side"]==side:dz*=1-taper["strength"]*np.exp(-.5*((np.arange(64)-taper["center_index"])/taper["sigma_index"])**2)
  dz[[0,32]]=0.
  for r in (rr,r1,r2):
   old=P[r].copy();new=old.copy();new[:,2]+=dz;f0=hit(Q,QT,old[:,[0,2]]);f1=hit(Q,QT,new[:,[0,2]]);assert np.isfinite(f0).all()and np.isfinite(f1).all();new[:,1]+=f1-f0;D[r]=new-old
  newr=P[rr]+D[rr];newr1=P[r1]+D[r1];O=P[ou]+c['outer_follow']*D[rr];D[ou]=O-P[ou];outxz=O[:,[0,2]]-newr[:,[0,2]];L=np.linalg.norm(outxz,axis=1);direc=outxz/L[:,None];v0=(newr[:,[0,2]]-newr1[:,[0,2]])*direc;m0=np.clip((newr[:,1]-newr1[:,1])/np.maximum(v0.sum(1),.04),-2.,.5);m1=[]
  for i,o in enumerate(ou):
   ids=np.array(sorted(E[o]-set(ou)-set(ex)),int);vec=P[ids]-P[o];dr=vec[:,[0,2]]@direc[i];ok=dr>.15;v=vec[ok];m1.append(np.clip(np.sum(dr[ok]*v[:,1])/max(np.sum(dr[ok]**2),1.e-9),-1.5,1.5)if ok.any()else(O[i,1]-newr[i,1])/L[i])
  m1=np.array(m1);u=c['radial_parameter'];xx=newr[:,[0,2]]+u*outxz;Y=(2*u**3-3*u*u+1)*newr[:,1]+(u**3-2*u*u+u)*L*m0+(-2*u**3+3*u*u)*O[:,1]+(u**3-u*u)*L*m1;target=np.c_[xx[:,0],Y,xx[:,1]];newex=P[ex]+D[rr]+w[:,None]*(target-(P[ex]+D[rr]));f=hit(Q,QT,newex[:,[0,2]]);ok=np.isfinite(f);assert np.all((newex[ok,1]-f[ok])<=-c['exterior_clearance_min_mm']);D[ex]=newex-P[ex];D[ex[[0,32]]]=0.;fixed|=set(np.r_[rr,r1,r2,ex,ou]);outer_all.extend(ou.tolist());folds[side]=(rr,r1,r2,ex,ou);report['sides'][side]={'exterior_offset_minmax_mm':[float(np.nanmin(newex[:,1]-f)),float(np.nanmax(newex[:,1]-f))],'dz_minmax_mm':[float(dz.min()),float(dz.max())]}
 ee=np.array(list(ed));dist=np.linalg.norm(P[ee[:,0]]-P[ee[:,1]],axis=1);ii=np.r_[ee[:,0],ee[:,1]];jj=np.r_[ee[:,1],ee[:,0]];W=sp.csr_matrix((np.r_[dist,dist],(ii,jj)),shape=(n,n));dgeo=cg.dijkstra(W,indices=outer_all,min_only=True);free=np.array(sorted(set(np.flatnonzero(dgeo<c['outer_fade_mm']))-fixed-lock),int);fw=sp.csr_matrix((np.r_[1/dist,1/dist],(ii,jj)),shape=(n,n));L=sp.diags(np.asarray(fw.sum(1)).ravel())-fw;D[free]=sl.spsolve(L[free][:,free]+c['screen']*sp.eye(len(free)),-(L[free]@D));assert not np.any(D[list(host)]);report['max_move_mm']=float(np.linalg.norm(D,axis=1).max());report['moved']=int(np.count_nonzero(np.linalg.norm(D,axis=1)>1e-6));report['quality']=[quality(a[F+'__state_'+str(k)+'__P']*1000,a[F+'__state_'+str(k)+'__P']*1000+D,T,D,ed,folds)for k in range(15)];return D/1000.,folds,report
def balance_depth(D,folds):
 D=np.array(D,copy=True)
 for rr,r1,r2,ex,ou in folds.values():
  i=np.stack([rr,r1,r2]);d=D[i,1].copy();D[i,1]+=np.clip(.5*(d.mean(0)-d),-2.8e-5,2.8e-5)
 return D
