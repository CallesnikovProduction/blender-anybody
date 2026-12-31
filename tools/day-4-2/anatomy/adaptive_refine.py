"""Adaptive conforming red/green linear refinement of two paired surface carriers.
The method changes representation, not the piecewise linear reference surface.
Exact input geometry, edge resolution and protected domain are caller supplied.
No material, shading cure, face fitting, camera or subject data encoded here.
"""
from __future__ import annotations
import numpy as np,collections
F='FaceFit and folded lid margins';S='Cranial vault and cervical support'
def edges(T):
 E=collections.defaultdict(list)
 for i,t in enumerate(T):
  for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append(i)
 assert all(1<=len(v)<=2 for v in E.values());return E
def geom(P,T):
 Q=P[T];N=np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]);A=np.linalg.norm(N,axis=1);return A,N/np.maximum(A[:,None],1e-30)
def quality(P,T):
 A,_=geom(P,np.asarray(T));Q=P[np.asarray(T)];L=np.sum(np.linalg.norm(np.roll(Q,-1,axis=1)-Q,axis=2)**2,axis=1);return 2*np.sqrt(3)*A/L
def smooth(x):
 x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))
def select(P,T,locked,c):
 E=edges(T);keys=np.asarray(sorted(E));Q=P[keys]*1000.;m=Q.mean(1);x,y,z=m.T
 # Smooth resolution band with no hard rectangular topology mask; finest at
 # the requested bulk area, reaching native coarse scale toward the collar.
 r=np.asarray(c['center_abs_x_y_z_mm']);sig=np.asarray(c['sigma_mm']);score=np.exp(-.5*np.sum(((np.c_[abs(x),y,z]-r)/sig)**2,axis=1));target=c['fine_edge_mm']+(c['coarse_edge_mm']-c['fine_edge_mm'])*(1-score)
 length=np.linalg.norm(Q[:,1]-Q[:,0],axis=1);set0={tuple(e)for e,r,l in zip(keys,target,length)if l>r and len(E[tuple(e)])==2 and not(set(E[tuple(e)])&locked)}
 return E,set0

def subdivide(P,T,chosen):
 N=len(P);F0=len(T);mid_edges=np.asarray(sorted(chosen),int).reshape(-1,2);mid={tuple(e):N+i for i,e in enumerate(mid_edges)};V=np.vstack((P,P[mid_edges].mean(1)));TT=T.tolist();parents=list(range(F0))
 for i,t in enumerate(T):
  t=list(map(int,t));m=[mid.get(tuple(sorted((t[j],t[(j+1)%3]))))for j in range(3)];k=sum(v is not None for v in m)
  if not k:continue
  if k==1:
   j=next(j for j in range(3)if m[j]is not None);a,b,c=[t[(j+q)%3]for q in range(3)];h=m[j];children=[[a,h,c],[h,b,c]]
  elif k==2:
   j=next(j for j in range(3)if m[j]is None);a,b,c=[t[(j+q)%3]for q in range(3)];h,k=m[(j+1)%3],m[(j+2)%3];options=([[h,c,k],[a,b,h],[a,h,k]],[[h,c,k],[a,b,k],[b,h,k]]);children=max(options,key=lambda x:float(min(quality(V,x))))
  else:
   a,b,c=t;h,j,k=m;children=[[a,h,k],[h,b,j],[k,j,c],[h,j,k]]
  TT[i]=children[0]
  for q in children[1:]:TT.append(q);parents.append(i)
 TT=np.asarray(TT,int);parent=np.asarray(parents,int);count=np.bincount(parent,minlength=F0);split=np.flatnonzero(count>1);bary=np.zeros((len(TT),3,3))
 W={i:{i:1.}for i in range(N)};W.update({N+i:{int(e[0]):.5,int(e[1]):.5}for i,e in enumerate(mid_edges)})
 for i,(t,j)in enumerate(zip(TT,parent)):
  source=T[j]
  for l,v in enumerate(t):
   assert set(W[v])<=set(source)
   bary[i,l]=[W[v].get(k,0.)for k in source]
 assert np.array_equal(bary.sum(2),np.ones(bary.shape[:2]));assert np.array_equal(TT[:F0][count==1],T[count==1]);assert np.max(np.linalg.norm(V[TT]-bary@P[T[parent]],axis=-1))<1e-12
 E0,E1=edges(T),edges(TT);boundary=set(e for e,v in E0.items()if len(v)==1);expected=set()
 for a,b in boundary:
  if (a,b)in mid:expected|={tuple(sorted((a,mid[a,b]))),tuple(sorted((b,mid[a,b])))}
  else:expected.add((a,b))
 assert expected=={e for e,v in E1.items()if len(v)==1};A,U=geom(P,T);B,X=geom(V,TT);area=np.bincount(parent,weights=B,minlength=F0)/A;dot=np.einsum('ij,ij->i',X,U[parent]);assert np.max(abs(area-1))<1e-6 and np.min(dot)>.999999 and np.min(B)>1e-14
 q0,q1=quality(P,T),quality(V,TT);assert np.min(q1)>min(.02,np.min(q0)*.49) and np.all(q1>=.35*q0[parent])
 return dict(P=V,T=TT,parent=parent,mids=mid_edges,bary=bary,split=split,edge_order=np.asarray(sorted(E1),int),quality_old_new=[float(min(q0)),float(min(q1))],area_replay=float(max(abs(area-1))),normal_dot=float(min(dot)),boundary_old=len(boundary),boundary_new=len(expected))

def plan(A,c,locked):
 p={r:np.asarray(A[r+'_v'])for r in (F,S)};t={r:np.asarray(A[r+'_t'])for r in (F,S)};e={};chosen={}
 for r in (F,S):e[r],chosen[r]=select(p[r],t[r],locked[r],c['roles'][r])
 fb=np.unique(np.asarray([x for x,v in e[F].items()if len(v)==1]).ravel());sb=np.unique(np.asarray([x for x,v in e[S].items()if len(v)==1]).ravel());dist=np.linalg.norm(p[F][fb,None,:]-p[S][sb][None,:,:],axis=2);ii=dist.argmin(1);dd=dist[np.arange(len(fb)),ii];seam={int(a):int(sb[b])for a,b,z in zip(fb,ii,dd)if z<c['seam_match_m']};assert len(seam)==c['expected_seam_pairs'] and len(set(seam.values()))==len(seam)
 paired=[]
 for fe,fs in e[F].items():
  if len(fs)!=1 or any(i not in seam for i in fe):continue
  se=tuple(sorted(seam[i]for i in fe));ss=e[S].get(se);assert len(ss)==1
  if c['split_shared_seam'] and not (set(fs)&locked[F] or set(ss)&locked[S]):
   # Both existing boundary edges receive corresponding old-endpoint midpoint;
   # retain protected seam triangles unchanged rather than force a split.
   if np.linalg.norm(p[F][fe[0]]-p[F][fe[1]])*1000.>c['seam_target_edge_mm']:
    chosen[F].add(fe);chosen[S].add(se);paired.append((fe,se))
 out={r:subdivide(p[r],t[r],chosen[r])for r in (F,S)}
 for r,v in out.items():assert not set(v['split'])&locked[r]
 fm={tuple(x):len(p[F])+i for i,x in enumerate(out[F]['mids'])};sm={tuple(x):len(p[S])+i for i,x in enumerate(out[S]['mids'])};allseam=list(seam.items())+[(fm[a],sm[b])for a,b in paired];seam_error=max(np.linalg.norm(out[F]['P'][i]-out[S]['P'][j])for i,j in allseam);assert seam_error<c['max_seam_gap_m']
 return out,allseam,paired
