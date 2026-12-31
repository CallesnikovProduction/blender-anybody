"""Model-only smooth cheek/alar relief: local chart MLS, short compact crease,
broad convex soft tissue, graph/dihedral regularization and deterministic guard.
Geometry is moved, not material normals. Runtime parameters/shape inputs external.
"""
import numpy as np,collections,json,argparse,hashlib
from pathlib import Path
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
F='FaceFit and folded lid margins'
def sha(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def smooth(x):
 x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))
def window(x,a,b,l,h):return smooth((x-a)/l)*smooth((b-x)/h)
def edges(T):
 e=collections.defaultdict(list)
 for i,t in enumerate(T):
  for a,b in zip(t,np.roll(t,-1)):e[tuple(sorted((int(a),int(b))))].append(i)
 return e
def geometry(P,T):
 v=P[T];N=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]);A=np.linalg.norm(N,axis=1);return A,N/A[:,None]
def angle(P,T,pairs):
 _,N=geometry(P,T);return np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',N[pairs[:,0]],N[pairs[:,1]]),-1,1)))
def quality(P,T,D,ep,c,target):
 Q=P[T];V=(P+D)[T];A,N=geometry(P,T);B,X=geometry(P+D,T);r=B/A;dot=(N*X).sum(1)
 u=np.stack((Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]),axis=2);v=np.stack((V[:,1]-V[:,0],V[:,2]-V[:,0]),axis=2);G=np.einsum('...ki,...kj->...ij',u,u);G1=np.einsum('...ki,...kj->...ij',v,v);C=np.linalg.inv(np.linalg.cholesky(G));ss=np.sqrt(np.maximum(0,np.linalg.eigvalsh(C@G1@np.swapaxes(C,-1,-2))));a=angle(P,T,ep);b=angle(P+D,T,ep)
 z={'min_area':float(r.min()),'max_area':float(r.max()),'min_dot':float(dot.min()),'min_principal':float(ss.min()),'max_principal':float(ss.max()),'growth_deg':float(max(b-a)), 'new_over90':int(np.count_nonzero((b>90)&(a<=90))),'target_p95_before_deg':float(np.percentile(a[target],95)), 'target_p95_after_deg':float(np.percentile(b[target],95))}
 z['pass']=bool(z['min_area']>=c['area_min'] and z['max_area']<=c['area_max'] and z['min_dot']>=c['normal_dot_min'] and z['min_principal']>=c['stretch_min'] and z['max_principal']<=c['stretch_max'] and z['growth_deg']<=c['max_growth_deg'] and not z['new_over90'] and z['target_p95_after_deg']<=z['target_p95_before_deg']+1e-8)
 return z
def mls(P,T,ids,c):
 A,_=geometry(P,T);mass=np.zeros(len(P))
 for j in range(3):np.add.at(mass,T[:,j],A/6.)
 q=np.zeros(len(P));a=abs(P[:,0]-c['center_x_mm'])
 # Local anterior chart only, no hidden skull or surface completion.
 for i in ids:
  X=P-P[i];r=c['mls_radius_mm']+c['mls_radius_cheek_factor']*max(0.,a[i]-c['mls_radius_cheek_start_mm']);rr=np.linalg.norm(X[:,[0,2]],axis=1);ok=(rr<r)&(abs(X[:,1])<c['mls_depth_range_mm'])&(np.sign(P[:,0]-c['center_x_mm'])==np.sign(P[i,0]-c['center_x_mm']))&(P[:,1]<c['mls_anterior_limit_mm']);j=np.flatnonzero(ok)
  if len(j)<8:continue
  t=X[j][:,[0,2]]/r;u,v=t.T;B=np.c_[np.ones(len(j)),u,v,u*u,u*v,v*v];w=np.maximum(1-(rr[j]/r)**2,0.)**3*np.sqrt(mass[j]/max(np.median(mass[j]),1e-6));y=X[j,1];pen=np.diag([0,0,0,c['mls_ridge'],c['mls_ridge'],c['mls_ridge']]);beta=np.linalg.solve(B.T@(w[:,None]*B)+pen+1e-8*np.eye(6),B.T@(w*y))
  # Robust fit limits the effect of inherited profile discontinuities outside
  # the intended anterior skin chart.
  r0=y-B@beta;w*=np.minimum(1.,c['mls_robust_mm']/np.maximum(abs(r0),1e-8));beta=np.linalg.solve(B.T@(w[:,None]*B)+pen+1e-8*np.eye(6),B.T@(w*y));q[i]=np.clip(beta[0],-c['mls_cap_mm'],c['mls_cap_mm'])
 return q
def solve(a,mp,old,c):
 P=a[F+'__P']*1000.;T=a[F+'__T'];assert np.array_equal(T,mp['T']);E=edges(T);keys=np.asarray(sorted(E));ee=np.array([k for k in keys.tolist() if len(E[tuple(k)])==2],int);ep=np.asarray([E[tuple(e)]for e in ee]);n=len(P);A,X=geometry(P,T)
 # Old protected parents remain unchanged. Child midpoint of a protected pair
 # receives the same zero displacement. No moved groom/eye/contact/witness.
 oldT=old[F+'__T'];lock=set(oldT[mp['locked_parents']].ravel());N0=len(old[F+'__P'])
 for i,(x,y)in enumerate(mp['mids']):
  if x in lock and y in lock:lock.add(N0+i)
 lock.update(T[a[F+'__external_contact_parents']].ravel().tolist())
 x,y,z=P.T;ax=abs(x-c['center_x_mm']);w=window(ax,*c['window_abs_x_mm'])*window(y,*c['window_y_mm'])*window(z,*c['window_z_mm'])
 lens=np.linalg.norm(P[keys[:,0]]-P[keys[:,1]],axis=1);ii=np.r_[keys[:,0],keys[:,1]];jj=np.r_[keys[:,1],keys[:,0]];G=sp.csr_matrix((np.r_[lens,lens],(ii,jj)),shape=(n,n));dist=dijkstra(G,indices=np.array(sorted(lock)),min_only=True);w*=smooth(dist/c['locked_fade_mm']);w[list(lock)]=0.;ids=np.flatnonzero(w>1e-5);assert len(ids)>0
 # Broad C2 convex volume and short alar crease; no direct line to lip.
 cheek=np.zeros(n)
 for k in c['cheek_lobes_mm']:
  r=((ax-k['center'][0])/k['radii'][0])**2+((z-k['center'][1])/k['radii'][1])**2;cheek-=k['amplitude_mm']*np.maximum(0.,1-r)**3
 k=c['crease'];t=np.clip((k['start_z_mm']-z)/(k['start_z_mm']-k['end_z_mm']),0.,1.);center=k['start_abs_x_mm']+(k['end_abs_x_mm']-k['start_abs_x_mm'])*t;crease=k['amplitude_mm']*(64*t**3*(1-t)**3)*np.maximum(0.,1-((ax-center)/k['halfwidth_mm'])**2)**3
 fair=mls(P,T,ids,c);target=w*(cheek+crease+c['mls_gain']*fair)
 # Normalize local graph weights. Smooth displacement and its gradient,
 # solving an explicit screened system rather than painting new normals.
 adj=sp.csr_matrix((np.r_[1/lens,1/lens],(ii,jj)),shape=(n,n));l=sp.eye(n)-sp.diags(1/np.maximum(np.asarray(adj.sum(1)).ravel(),1e-20))@adj;g=l[:,ids].toarray()
 base=angle(P,T,ep);mid=P[ee].mean(1);m=np.c_[abs(mid[:,0]-c['center_x_mm']),mid[:,1],mid[:,2]]
 lo=np.asarray(c['alar_target_lo_mm']);hi=np.asarray(c['alar_target_hi_mm']);targetreg=np.all((m>=lo)&(m<=hi),axis=1)&(base>=c['alar_angle_threshold_deg'])
 anymove=np.isin(T[ep],ids).any(axis=(1,2));activeedge=anymove.copy();J=np.zeros((len(ep),len(ids)));h=c['angle_diff_step_mm']
 for j,i in enumerate(ids):
  mask=np.isin(T[ep],i).any(axis=(1,2));q=P.copy();q[i,1]+=h;ap=angle(q,T,ep[mask]);q[i,1]-=2*h;am=angle(q,T,ep[mask]);J[mask,j]=(ap-am)/(2*h)
 targetreg&=anymove;assert targetreg.any()
 want=-np.minimum(c['alar_angle_reduction_cap_deg'],c['alar_angle_reduction_fraction']*np.maximum(base-c['alar_angle_threshold_deg'],0.));rw=np.zeros(len(ep));rw[targetreg]=c['alar_angle_weight'];rw[activeedge&~targetreg]=c['ordinary_angle_weight']
 # Linearized angular regularization plus broad smooth target. Only geometric
 # native constraint chooses final trust scale (same field, no alternate art).
 AA=np.eye(len(ids))+c['laplacian_weight']*(g.T@g)+(J*rw[:,None]).T@(J*rw[:,None]);rhs=target[ids]+(J*rw[:,None]).T@(want*rw*targetreg)
 sol=np.linalg.solve(AA,rhs);D=np.zeros_like(P);D[ids,1]=sol
 D*=min(1.,c['max_displacement_mm']/max(np.linalg.norm(D,axis=1).max(),1e-9));full=D.copy();selected=None;rows=None
 for scale in c['trust_scales']:
  V=full*scale;qq=[quality(a[F+'__state_'+str(i)+'__P']*1000.,T,V,ep,c,targetreg)for i in range(c['expected_states'])]
  if all(k['pass']for k in qq) and max(np.linalg.norm(V,axis=1))>=c['minimum_useful_displacement_mm']:selected=scale;rows=qq;D=V;break
 report={'decision':'PASS'if selected is not None else 'HOLD','selected_trust_scale':selected,'pre_guard_max_displacement_mm':float(np.linalg.norm(full,axis=1).max()),'moved_gt_0p05mm':int(np.count_nonzero(np.linalg.norm(D,axis=1)>.05)),'max_displacement_mm':float(np.linalg.norm(D,axis=1).max()),'max_xyz_mm':abs(D).max(0).tolist(),'locked_vertices':len(lock),'active_ids':ids.tolist(),'target_edge_ids':ee[targetreg].tolist(),'target_edge_angles_before_after':np.c_[base[targetreg],angle(P+D,T,ep)[targetreg]].tolist(),'field_range_mm':[float(D[:,1].min()),float(D[:,1].max())],'states':rows,'analytic_components':{'target_range_mm':[float(target.min()),float(target.max())],'cheek_range_mm':[float(cheek.min()),float(cheek.max())],'crease_max_mm':float(crease.max()),'fair_range_mm':[float(fair.min()),float(fair.max())]}}
 assert not np.any(D[list(lock)]);return D/1000.,np.array(sorted(lock),int),report
def main():
 p=argparse.ArgumentParser()
 for k in ('native','map','old','config','out','report'):p.add_argument('--'+k,required=True)
 x=p.parse_args();a=np.load(x.native);m=np.load(x.map);o=np.load(x.old);c=json.load(open(x.config));D,L,r=solve(a,m,o,c);Path(x.report).write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items()if k not in ('active_ids','target_edge_ids','target_edge_angles_before_after','states')})
 if r['decision']=='PASS':np.savez_compressed(x.out,delta=D,locked=L,target_edge_ids=r['target_edge_ids'])
if __name__=='__main__':main()
