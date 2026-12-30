"""Model-only bounded closure-fan fairing, not a landmark/photo fitter.
Native vertex indexing, material interfaces, and projected contour remain fixed.
The solver produces an explicit private model-coordinate delta for Blender replay.
"""
import numpy as np, json, collections
from pathlib import Path
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
w=Path(__file__).parent
p=np.load(w/'native-features.npz')['face']*1e3
raw=json.loads((w/'face-topology.json').read_text());T=np.asarray(raw['polys']);mat=np.asarray(raw['mat']);assert (T.shape[1]==3)
E=collections.defaultdict(list);adj=collections.defaultdict(set)
for i,t in enumerate(T):
 for a,b in zip(t,np.roll(t,-1)):
  E[tuple(sorted((int(a),int(b))))].append(i);adj[int(a)].add(int(b));adj[int(b)].add(int(a))
m=[set(T[mat==i].ravel()) for i in [0,1,2]];outer=m[0]&m[1];crease=m[1]&m[2];inner=m[2]-m[1]
# A natural crease should roll into the interior; preserve projected opening,
# all outer/commissure anchors, and the deeper lip cushion outside this fan.
ends={min(crease,key=lambda i:p[i,0]),max(crease,key=lambda i:p[i,0])}
free=np.array(sorted((m[2]|{j for i in crease for j in adj[i] if j in m[1]})-outer-ends));fi={int(i):j for j,i in enumerate(free)}
assert set(free).isdisjoint(outer|ends)
I=[(e,ids) for e,ids in E.items() if len(ids)==2];I=[(e,ids) for e,ids in I if any(v in fi for v in T[ids].ravel())]
Iidx=np.array([ids for e,ids in I]);n=len(free)
label=np.array([sorted(mat[ids].tolist())==[1,2] for e,ids in I]);outerlabel=np.array([sorted(mat[ids].tolist())==[0,1] for e,ids in I]);

def normals(Q):
 X=Q[T];N=np.cross(X[:,1]-X[:,0],X[:,2]-X[:,0]);return N/np.linalg.norm(N,axis=1)[:,None]
def ang(Q):
 N=normals(Q);return np.degrees(np.arccos(np.clip(np.sum(N[Iidx[:,0]]*N[Iidx[:,1]],axis=1),-1,1)))
base=ang(p)
# Reduce abrupt *additional* crease mismatch toward a soft roll, not erase
# all lip shadow. All adjacent non-interface edges penalize new high angles.
# Direct residual target in normal angle avoids ill-conditioned XY slopes.
limit=np.where(label,np.minimum(base,np.maximum(32.,base*.72)),base+4.)
limit[outerlabel]=np.minimum(base[outerlabel],np.maximum(18.,base[outerlabel]*.78))
weight=np.where(label,1.0,np.where(outerlabel,1.5,3.0))
# Near center preserve shift regularization. End commissures fixed above.
smooth_pairs=[(a,b) for a,b in E if a in fi and b in fi];ps=np.array([(fi[a],fi[b]) for a,b in smooth_pairs]);
reg=np.array([1. if i in inner else 1.4 for i in free]);
def residual(x):
 q=p.copy();q[free,1]+=x;A=ang(q)
 return np.r_[weight*np.maximum(0,(A-limit))/12.,1.35*reg*x,0.65*(x[ps[:,0]]-x[ps[:,1]])]
J=lil_matrix((len(I)+n+len(ps),n),dtype=np.int8)
for k,(e,ids) in enumerate(I):
 for v in set(T[ids].ravel()):
  if v in fi:J[k,fi[v]]=1
for j in range(n):J[len(I)+j,j]=1
for j,(a,b) in enumerate(ps):J[len(I)+n+j,[a,b]]=1
cap=np.array([.90 if i in inner else .70 for i in free])
f=least_squares(residual,np.zeros(n),bounds=(-cap,cap),jac_sparsity=J.tocsr(),max_nfev=85,ftol=1e-6,xtol=1e-6,gtol=1e-6,verbose=0)
q=p.copy();q[free,1]+=f.x;A=ang(q)
print('solver',f.status,f.nfev,'vertices',n,'bound_hits',int(np.count_nonzero(np.abs(f.x)>.99*cap)),'max/median abs delta',np.max(abs(f.x)),np.median(abs(f.x)))
for tag,idx in [('crease',label),('outer',outerlabel),('local',~(label|outerlabel))]:
 if not np.any(idx):continue
 print(tag,'before',np.percentile(base[idx],[0,50,95,100]).round(3),'after',np.percentile(A[idx],[0,50,95,100]).round(3),'max growth',max(A[idx]-base[idx]))
# Preflight only, no Blender native changes here. This deterministic proposal
# is selected only by explicit lead release and separate geometry acceptance.
X=p[T];Y=q[T];u=np.cross(X[:,1]-X[:,0],X[:,2]-X[:,0]);v=np.cross(Y[:,1]-Y[:,0],Y[:,2]-Y[:,0]);act=np.any(np.isin(T,free),axis=1);ratio=np.linalg.norm(v,axis=1)/np.linalg.norm(u,axis=1);dot=np.sum(u*v,axis=1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1));print('affected face ratio min/max',min(ratio[act]),max(ratio[act]),'min dot',min(dot[act]));
report={'solver_status':int(f.status),'evaluations':int(f.nfev),'affected_vertices':n,'max_delta_mm':float(np.max(abs(f.x))),'outer_vertices':sorted(int(i) for i in outer),'protected_corners':sorted(int(i) for i in ends),'crease_before_deg':np.percentile(base[label],[0,50,95,100]).tolist(),'crease_after_deg':np.percentile(A[label],[0,50,95,100]).tolist(),'local_growth_deg':float(max(A[~(label|outerlabel)]-base[~(label|outerlabel)])),'area_ratio_min':float(min(ratio[act])),'area_ratio_max':float(max(ratio[act])),'normal_dot_min':float(min(dot[act])),'replay':{'vertex_ids':free.tolist(),'delta_world_y_m':(f.x/1e3).tolist()}}
(w/'mouth-pilot-plan.json').write_text(json.dumps(report,indent=2));np.savez_compressed(w/'mouth-pilot-plan.npz',face=q/1e3,face_delta=(q-p)/1e3)
