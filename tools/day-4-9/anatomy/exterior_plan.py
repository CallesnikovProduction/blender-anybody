"""Model-only derive exact true closed exterior from coincident anterior rim.
No new optical/pigment dimensions. Output source role/parent and point maps.
"""
import numpy as np,collections
from scipy.spatial import cKDTree
def edges(T):
 E=collections.defaultdict(list)
 for i,t in enumerate(T):
  for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append(i)
 return E
def components(T,cut):
 E=edges(T);adj=collections.defaultdict(set)
 for e,v in E.items():
  if e in cut:continue
  assert len(v)==2
  adj[v[0]].add(v[1]);adj[v[1]].add(v[0])
 rem=set(range(len(T)));comps=[]
 while rem:
  stack=[rem.pop()];out=[]
  while stack:
   i=stack.pop();out.append(i);q=adj[i]&rem;stack.extend(q);rem-=q
  comps.append(np.array(sorted(out),int))
 return comps
def plan(a,side,c):
 sc='Scleral volume '+side;co='Corneal shell '+side
 P=a[sc+'__P'];T=a[sc+'__T'];Q=a[co+'__P'];U=a[co+'__T'];M=a[co+'__M'];E=edges(U);C={e for e,v in E.items()if len(set(M[v]))>1 and 0 in M[v]};rim=np.array(sorted({v for e in C for v in e}),int);dd,ii=cKDTree(P).query(Q[rim]);assert len(rim)==c['expected_rim_vertices'] and len(set(ii))==len(rim)and max(dd)<=c['weld_tolerance_m'];rm=dict(zip(rim.tolist(),ii.tolist()));cut={tuple(sorted(rm[i]for i in e))for e in C};assert cut<=set(edges(T)) and len(cut)==len(rim)
 comps=components(T,cut);assert len(comps)==2;ext=max(comps,key=len);bur=min(comps,key=len);assert len(ext)==c['expected_sclera_outer_triangles'] and len(bur)==c['expected_sclera_inner_triangles'];front=np.flatnonzero(M==0);assert len(front)==c['expected_front_triangles']
 skeep=np.unique(T[ext]);ckeep=np.array(sorted(set(U[front].ravel())-set(rim)),int);sm=np.full(len(P),-1,int);sm[skeep]=np.arange(len(skeep));cm=np.full(len(Q),-1,int);cm[ckeep]=len(skeep)+np.arange(len(ckeep));cm[rim]=sm[ii];assert np.all(cm[U[front]]>=0)
 V=np.vstack([P[skeep],Q[ckeep]]);TT=np.vstack([sm[T[ext]],cm[U[front]]]);role=np.r_[np.zeros(len(ext),int),np.ones(len(front),int)];parent=np.r_[ext,front];EE=edges(TT);assert all(len(v)==2 for v in EE.values()) and len({tuple(sorted(t))for t in TT})==len(TT)
 directed=collections.Counter((int(t[j]),int(t[(j+1)%3]))for t in TT for j in range(3));assert all(directed[e]==directed[e[::-1]]==1 for e in EE)
 assert len(V)-len(EE)+len(TT)==2
 ar=np.cross(V[TT][:,1]-V[TT][:,0],V[TT][:,2]-V[TT][:,0]);assert np.min(np.linalg.norm(ar,axis=1))>1.e-14
 vol=float(np.einsum('ij,ij->i',V[TT][:,0],np.cross(V[TT][:,1],V[TT][:,2])).sum()/6);assert vol>0
 N=np.asarray(sorted(EE),int);lookup={tuple(e):k for k,e in enumerate(N)};loops=np.array([lookup[tuple(sorted((int(i),int(j))))]for t in TT for i,j in zip(t,np.roll(t,-1))],int)
 # The two original active materials use identical D41 rest semantic fields.
 # Verify coincidence separately and record any float tolerance, no rescaling.
 fields={};errors={}
 for name in ('D41_EyeCoord','D41_IrisRadius','D41_PupilRadius','D41_Anterior'):
  x=a[sc+'__attr__'+name];y=a[co+'__attr__'+name];err=float(np.max(abs(x[ii]-y[rim])));assert err<=c['field_tolerance_m'],(name,err);fields[name]=np.concatenate([x[skeep],y[ckeep]]);errors[name]=err
 uv=np.concatenate([a[sc+'__attr__EYE_OPTIC_XZ'].reshape(-1,3,2)[ext],a[co+'__attr__EYE_OPTIC_XZ'].reshape(-1,3,2)[front]]).reshape(-1,2)
 return dict(P=V,T=TT,source_role=role,source_parent=parent,sclera_keep_vertices=skeep,cornea_keep_vertices=ckeep,sclera_outer_parents=ext,sclera_inner_parents=bur,cornea_front_parents=front,sclera_to_outer=sm,cornea_to_outer=cm,source_rim_cornea=rim,source_rim_sclera=ii,ordered_edges=N,loop_edges=loops,uv=uv,fields=fields,field_error=errors,signed_volume_m3=vol)
