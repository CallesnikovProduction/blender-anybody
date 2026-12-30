"""Broad existing-connectivity native depth fairing. No photo fit, no topology or custom normals."""
import numpy as np, collections, heapq, json, hashlib
from pathlib import Path
from scipy import sparse
from scipy.sparse.linalg import spsolve
def edges(T):
 e=collections.defaultdict(list)
 for i,t in enumerate(T):
  for a,b in zip(t,np.roll(t,-1)):e[tuple(sorted((int(a),int(b))))].append(i)
 return e
def geometry(P,T):
 X=P[T];N=np.cross(X[:,1]-X[:,0],X[:,2]-X[:,0]);A=np.linalg.norm(N,axis=1);return A,N/np.maximum(A[:,None],1e-30)
def unit(N):return N/np.maximum(np.linalg.norm(N,axis=-1,keepdims=True),1e-30)
def angles(a,b):return np.degrees(np.arccos(np.clip(np.sum(unit(a)*unit(b),axis=-1),-1,1)))
def smooth(x):
 x=np.clip(x,0,1);return x*x*x*(10+x*(-15+6*x))
def fair(P_m,T,M,corner,eye,host,contacts,c):
 P=P_m*1000.;T=np.asarray(T,dtype=int);M=np.asarray(M,dtype=int);N=len(P);E=edges(T);boundary=[e for e,fs in E.items()if len(fs)==1];bd=set(v for e in boundary for v in e);cn=np.zeros_like(P);np.add.at(cn,T.ravel(),corner);cn=unit(cn)
 lip=set(T[M==1].ravel());crease=set(T[M==2].ravel());outer=lip&set(T[M==0].ravel());mx=P[list(outer),0];cx=(mx.min()+mx.max())*.5
 nosecore=set(np.where((np.abs(P[:,0]-cx)<12)&(P[:,1]<-64)&(P[:,2]>-21)&(P[:,2]<16))[0]);oldanchors=set(c['nose_anchor_ids'])|set(c['lip_anchor_ids']);nostrilpar={f for e in c['nostril_fold_edges'] for f in E[tuple(sorted(e))]}
 protected_par=set(host)|set(contacts)|{i for i,t in enumerate(T)if set(t)&(set(eye)|bd|crease) or set(t)<=nosecore}|nostrilpar;lock=set(T[sorted(protected_par)].ravel())|oldanchors|nosecore
 assert all(int(i) in lock for i in eye)
 x,y,z=P.T;xx=abs(x-cx);per=(1-smooth((xx-34)/14))*smooth((z+84)/12)*(1-smooth((z+29)/10))*(1-smooth((y+38)/12));ala=(1-smooth((xx-18)/13))*smooth((z+36)/14)*(1-smooth((z+6)/9))*(1-smooth((y+45)/12));region=1-(1-per)*(1-ala);islip=np.array([i in lip|crease for i in range(N)])
 nbr=collections.defaultdict(dict)
 for a,b in E:
  l=float(np.linalg.norm(P[a]-P[b]));nbr[a][b]=l;nbr[b][a]=l
 dist=np.full(N,np.inf);heap=[]
 for i in lock:dist[i]=0;heapq.heappush(heap,(0.,i))
 while heap:
  d,i=heapq.heappop(heap)
  if d!=dist[i]:continue
  for j,l in nbr[i].items():
   u=d+l
   if u<dist[j]:dist[j]=u;heapq.heappush(heap,(u,j))
 prot=smooth((dist-.1)/c['protect_transition_mm']);cap=np.maximum(c['perioral_cap_mm']*per,c['alar_cap_mm']*ala)*prot;cap[islip]=np.minimum(cap[islip],c['lip_cap_mm']);cap[list(lock)]=0.;cap*=smooth((abs(cn[:,1])-.08)/.25)
 rr=[];cc=[];dd=[];rhs=[];row=0
 for a,b in E:
  if cap[a]==cap[b]==0.:continue
  na,nb=cn[a],cn[b]
  if na@nb<.25:continue
  n=unit(na+nb)
  if abs(n[1])<.18:continue
  d=P[b]-P[a];l=np.linalg.norm(d);weight=c['tangent_weight']*np.sqrt(max(region[a],region[b]))/np.sqrt(max(l,.2));rr.extend((row,row));cc.extend((int(a),int(b)));dd.extend((-n[1]*weight,n[1]*weight));rhs.append(-float(n@d)*weight);row+=1
 H=sparse.csr_matrix((dd,(rr,cc)),shape=(row,N));rhs=np.asarray(rhs);Eweight=collections.defaultdict(float);mass=np.zeros(N)
 for t in T:
  X=P[t];cross=np.linalg.norm(np.cross(X[1]-X[0],X[2]-X[0]));mass[t]+=max(cross*.5,.04)/3
  for j in range(3):
   a,b,d=t[j],t[(j+1)%3],t[(j+2)%3];u,v=P[b]-P[a],P[d]-P[a];co=float(u@v)/max(float(np.linalg.norm(np.cross(u,v))),.08);Eweight[tuple(sorted((int(b),int(d))))]+=.5*np.clip(co,-8,8)
 rr=[];cc=[];dd=[];diag=np.zeros(N)
 for (a,b),v in Eweight.items():
  rr.extend((a,b));cc.extend((b,a));dd.extend((-v,-v));diag[a]+=v;diag[b]+=v
 rr.extend(range(N));cc.extend(range(N));dd.extend(diag);K=sparse.csr_matrix((dd,(rr,cc)),shape=(N,N));mass=np.maximum(mass,.04);roww=region*prot*(np.where(islip,c['lip_curvature_weight'],1.));C=sparse.diags(roww/np.sqrt(mass))@K
 lam=np.where(ala>per,c['alar_lambda_mm'],c['perioral_lambda_mm']);lam=np.where(islip,c['lip_lambda_mm'],lam);lam=np.maximum(c['min_lambda_mm'],lam*np.sqrt(region*prot));fd=np.sqrt(mass)/lam**2;free=np.flatnonzero(cap>1e-4);A=sparse.vstack([H[:,free],C[:,free],sparse.diags(fd[free])],format='csr');rhs=np.r_[rhs,-C@P[:,1],np.zeros(len(free))];H2=(A.T@A).tocsr();r=A.T@rhs;d=spsolve(H2.tocsc(),r);bounds=cap[free];fixed=np.zeros(len(free),bool);sol=np.zeros(len(free))
 for _ in range(20):
  bad=(~fixed)&(abs(d)>bounds+1e-8)
  if not bad.any():break
  fixed|=bad;sol[bad]=np.sign(d[bad])*bounds[bad];u=np.where(~fixed)[0];f=np.where(fixed)[0];d[f]=sol[f]
  if len(u):d[u]=spsolve(H2[u][:,u].tocsc(),r[u]-H2[u][:,f]@sol[f])
 assert max(abs(d)-bounds)<1e-6
 delta=np.zeros(N);delta[free]=d;A0,N0=geometry(P,T);act=np.any(np.isin(T,np.where(abs(delta)>1e-8)[0]),axis=1)
 for scale in np.linspace(1.,.25,16):
  Q=P.copy();Q[:,1]+=scale*delta;A1,N1=geometry(Q,T);ratio=A1[act]/A0[act];dot=np.sum(N0[act]*N1[act],axis=1)
  if min(ratio)>=.55 and max(ratio)<=1.6 and min(dot)>=.8:break
 else:raise ValueError('quality')
 delta*=scale;witness={}
 for e in c['witness_edges']:
  ps=E[tuple(sorted(e))]
  if len(ps)==2:witness[str(e)]=[float(angles(N0[ps[0]],N0[ps[1]])),float(angles(N1[ps[0]],N1[ps[1]]))]
 changed=np.where(abs(delta)>1e-4)[0];report=dict(locked_vertex_ids=sorted(int(i)for i in lock),protected_parent_triangles=sorted(int(i)for i in protected_par),changed_vertex_ids=changed.tolist(),witness_dihedral_deg=witness,max_delta_mm=float(max(abs(delta))),area_ratio_minmax=[float(min(ratio)),float(max(ratio))],normal_dot_min=float(min(dot)),quality_scale=float(scale),bound_hits=int(sum(fixed)))
 for tag,mask in [('perioral',per>=ala),('alar',ala>per),('lip',islip)]:
  sel=mask&(abs(delta)>1e-4);report[tag]={'moved':int(sel.sum()),'max_mm':float(max(abs(delta[sel])))if sel.any()else 0.,'rms_mm':float(np.sqrt(np.mean(delta[sel]**2)))if sel.any()else 0.}
 return delta/1000.,Q/1000.,report
if __name__=='__main__':
 w=Path(__file__).parent;a=np.load(w/'native-S20.npz');c=json.loads((w/'neutral-config.private.json').read_text());host=[i for a0,b0 in c['host_ranges']for i in range(a0,b0+1)];contacts=c['support_parent_ids']+list(range(c['folded_contact_start'],c['folded_contact_end']+1));assert len(set(host))==291;d,Q,R=fair(a['face'],a['tri'],a['mat'],a['corner_normals'],a['protected'],host,contacts,c);R['config']=c;R['delta_world_y_m']=d.tolist();h=hashlib.sha256();h.update(a['face'].astype('<f8').tobytes());h.update(a['tri'].astype('<i8').tobytes());h.update(a['mat'].astype('<i8').tobytes());R['native_fingerprint']=h.hexdigest();(w/'neutral-plan.private.json').write_text(json.dumps(R,indent=2));np.savez_compressed(w/'neutral-pilot.npz',face=Q,delta=d);print(R['witness_dihedral_deg'],R['max_delta_mm'],R['area_ratio_minmax'],R['normal_dot_min'],flush=True)
