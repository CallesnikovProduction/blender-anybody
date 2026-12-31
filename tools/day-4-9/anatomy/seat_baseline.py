"""Actual signed true-exterior station baseline and robust crossing corridor.
No new geometry is authored here. All distances model units/meters."""
import numpy as np,json,sys,collections
from pathlib import Path
from mathutils.bvhtree import BVHTree
from exterior_plan import plan
F='FaceFit and folded lid margins'
def winding(p,Q):
 A=Q[:,0]-p;B=Q[:,1]-p;C=Q[:,2]-p
 la=np.linalg.norm(A,axis=1);lb=np.linalg.norm(B,axis=1);lc=np.linalg.norm(C,axis=1)
 num=np.einsum('ij,ij->i',A,np.cross(B,C));den=la*lb*lc+(A*B).sum(1)*lc+(B*C).sum(1)*la+(C*A).sum(1)*lb
 return float(np.sum(2*np.arctan2(num,den))/(4*np.pi))
def signed(b,Q,p):
 h,n,i,d=b.find_nearest(tuple(p));w=winding(np.asarray(p),Q);return (-1 if abs(w)>.5 else 1)*float(d),w,int(i),np.array(h),np.array(n)
def adjacency(T):
 E=collections.defaultdict(set)
 for t in T:
  for a,b in zip(t,np.roll(t,-1)):E[a].add(b);E[b].add(a)
 return E
def match(E,r,others):
 oth=set(others);q={j:next(iter(E[i]&oth))for j,i in enumerate(r)if len(E[i]&oth)==1};u=set(q.values())
 for j,i in enumerate(r):
  if j not in q:
   s=E[i]&oth-u;assert len(s)==1;q[j]=next(iter(s))
 r=np.array([q[j]for j in range(len(r))]);assert len(set(r))==len(r);return r
def rings(a,s):
 P,T=a[F+'__P'],a[F+'__T'];E=adjacency(T);G=lambda n:np.flatnonzero(a[F+'__group__'+n]>0);rim=G('E24 '+s+' | rim');r1=np.r_[rim[0],G('E24 '+s+' | upper_ring1'),rim[32],G('E24 '+s+' | lower_ring1')];r2=np.r_[rim[0],G('E24 '+s+' | upper_ring2'),rim[32],G('E24 '+s+' | lower_ring2')];ex=match(E,rim,G('E24 '+s+' | first_exterior'));outer=match(E,ex,set.union(*(E[i]-set(ex)-set(rim)for i in ex)));return np.stack([rim,r1,r2,ex,outer])
def run(a,c):
 out={}
 for s in 'RL':
  q=plan(a,s,c);b=BVHTree.FromPolygons(q['P'].tolist(),q['T'].tolist(),all_triangles=True);Q=q['P'][q['T']];rr=rings(a,s);U=np.unique(rr);records=[];memo={}
  for k in range(c['expected_states']):
   P=a[F+'__state_'+str(k)+'__P'];sig=P[U].tobytes()
   if sig not in memo:
    d={int(i):signed(b,Q,P[i])[:3]for i in U};memo[sig]=np.array([[d[int(i)]for i in r]for r in rr])
   vals=memo[sig];records.append(vals)
  r=np.asarray(records);out[s]={'rings':rr.tolist(),'state_distance_m':r[:,:,:,0].tolist(),'state_winding':r[:,:,:,1].tolist(),'nearest_exterior_triangle':r[:,:,:,2].astype(int).tolist()}
  print(s,'unique states',len(memo),'baseline signed station min/max mm',[[float(r[:,j,:,0].min()*1000),float(r[:,j,:,0].max()*1000)]for j in range(5)],'winding near boundary',int(np.count_nonzero((abs(r[:,:,:,1])>.1)&(abs(r[:,:,:,1])<.9))))
 return out

def basal(X,M,c):
 out=[]
 for x in np.linspace(*c['basal_x_mm']):
  for y in np.linspace(*c['basal_y_mm']):
   h,_,i,_=X.ray_cast((float(x)*.001,float(y)*.001,float(c['basal_origin_z_mm'])*.001),(0,0,1),.5)
   out.append(None if h is None else (float(h.z),int(M[i]),int(i)))
 return out
