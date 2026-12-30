"""Exterior-only native shoulder fairing; immutable basal first-hit patch and center profile."""
import numpy as np
from relief_geometry import smooth,screened,basal_samples,tree,geometry

def plan_nose(P,T,M,g,lock,adj,edges,c,common):
 V=P*1000.;X=tree(P,T);floor=set()
 for orig in basal_samples(common):
  h,_,i,_=X.ray_cast(orig,(0,0,1),.5)
  if h is not None:floor.add(int(i))
 Flock=set(T[list(floor)].ravel());tx=P[common['tip_id'],0];tip_parents=set()
 for x in common['tip_x_offsets_mm']:
  for z0 in np.linspace(*common['tip_z_mm']):
   h,_,i,_=X.ray_cast((float(tx+x*.001),-.25,float(z0*.001)),(0,1,0),.5)
   if h is not None:tip_parents.add(int(i))
 tip_lock=set(T[list(tip_parents)].ravel());guard=Flock|tip_lock;ax=np.abs(V[:,0]-V[common['tip_id'],0]);z=V[:,2];wt=smooth((ax-c['inner_x_mm'])/c['medial_band_mm'])*smooth((c['outer_x_mm']-ax)/c['lateral_band_mm'])*smooth((z-c['lower_z_mm'])/c['lower_band_mm'])*smooth((c['upper_z_mm']-z)/c['upper_band_mm'])*smooth((-V[:,1]-c['anterior_start_mm'])/c['anterior_band_mm']);wt[list(lock|guard)]=0.;wt[common['tip_id']]=0.;ids,S,rhs=screened(V,adj,wt,-c['amp_mm']*wt,c['screen_lambda']);aff=np.isin(T,ids).any(1);fs=[];ee=[];rwt=[]
 for edge,rs in edges.items():
  if len(rs)!=2 or not aff[rs].any():continue
  fs.append(rs);ee.append(edge);rwt.append(max(wt[np.unique(T[rs])]))
 fs=np.array(fs);rwt=np.asarray(rwt)
 def angle(Y):
  _,n=geometry(Y*.001,T);return np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',n[fs[:,0]],n[fs[:,1]]),-1,1)))
 a0=angle(V);J=np.zeros((len(fs),len(ids)));e0=c['angle_eps_mm']
 for j,i in enumerate(ids):
  q=V.copy();q[i,1]+=e0;p0=angle(q);q[i,1]-=2*e0;p1=angle(q);J[:,j]=(p0-p1)/(2*e0)
 want=-np.minimum(c['angle_max_deg'],np.maximum(a0-c['angle_threshold_deg'],0.)*c['angle_fraction'])*rwt;lam=c['angle_lambda'];dy=np.zeros(len(V));dy[ids]=np.linalg.solve(S+lam*(J.T@J),rhs+lam*(J.T@want));dy*=min(1.,c['cap_mm']/max(max(abs(dy)),1e-9));D=np.zeros_like(P);D[:,1]=dy*.001;assert not np.any(D[list(guard|lock)]);a1=angle(V+D*1000.)
 return D,dict(method='Screened exterior shoulder depth and native angular continuity; all actual basal first-hit parents locked',floor_hit_parent_ids=sorted(floor),floor_locked_vertices=sorted(int(i)for i in Flock),tip_hit_parent_ids=sorted(tip_parents),tip_locked_vertices=sorted(int(i)for i in tip_lock),dihedral_edges=[dict(edge=[int(x)for x in e],old_deg=float(q),new_deg=float(r))for e,q,r in zip(ee,a0,a1)])
