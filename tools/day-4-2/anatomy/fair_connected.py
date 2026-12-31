"""Shared-carrier geometry fairing in model coordinates.
Local area-weighted quadratic surface fits propose normal displacement; a
screened graph bending solve preserves broad curvature and exact protected
parents/collars. The optional broad lateral prior is explicit runtime config.
No camera choice/subject dimensions, no normals or materials authored.
"""
from __future__ import annotations
import numpy as np,json,collections,hashlib
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
from adaptive_refine import F,S,edges,geom,smooth
ROLES=(F,S)
def build_from_map(A,doc):
 P={};T={};parent={};locks={}
 for r,m in doc['maps'].items():
  old=A[r+'_v'];M=np.asarray([[e[0][0],e[1][0]]for _,e in sorted(m['new_vertex_weights'].items(),key=lambda q:int(q[0]))]);P[r]=np.concatenate([old,old[M].mean(1)],axis=0);T[r]=np.asarray(m['new_triangles']);parent[r]=np.asarray(m['triangle_parent']);locks[r]=np.unique(T[r][np.isin(parent[r],m['locked_parent_triangles'])]);assert np.array_equal(T[r][m['host_parent_triangles']],A[r+'_t'][m['host_parent_triangles']])
 return P,T,parent,locks

def fair(P,T,locks,seam,c):
 nm=len(P[F]);sm=len(P[S]);G0=np.vstack((P[F],P[S]))*1000.;f=np.arange(nm);s=np.arange(sm)+nm
 for i,j in seam:s[j]=i
 use=np.unique(np.r_[f,s]);remap=np.empty(nm+sm,int);remap[use]=np.arange(len(use));f=remap[f];s=remap[s];V=G0[use];TF=f[T[F]];TS=s[T[S]];TT=np.vstack((TF,TS));E=np.asarray(sorted(edges(TT)),int);L0=np.linalg.norm(V[E[:,0]]-V[E[:,1]],axis=1);assert (L0>1e-6).all();lock=np.zeros(len(V),bool);lock[f[locks[F]]]=True;lock[s[locks[S]]]=True
 # Original shared seam and entire protected adjacent parents remain fixed;
 # the field and actual derivative are exactly zero across that coarse ring.
 lock[f[seam[:,0]]]=True
 x,y,z=V.T;absx=np.abs(x-c['center_x_mm']);domain=c['domain'];lock|=(z<domain['z_min'])|(z>domain['z_max'])|(absx<domain['x_abs_min'])|(y>domain['y_max'])
 free=np.flatnonzero(~lock);W=sparse.coo_matrix((np.r_[L0,L0],(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(len(V),len(V))).tocsr();dlock=dijkstra(W,indices=np.flatnonzero(lock),min_only=True);fade=smooth(dlock/c['collar_mm']);fade[lock]=0.;A,N=geom(V,TT);dual=np.zeros(len(V));nv=np.zeros_like(V)
 for k in range(3):np.add.at(dual,TT[:,k],A/3);np.add.at(nv,TT[:,k],N*A[:,None])
 nv=nv/np.maximum(np.linalg.norm(nv,axis=1)[:,None],1e-20)
 # geodesic, not Euclidean cross-cheek/lip neighborhoods. Area weights avoid
 # density-induced over-weighting at new refinement midpoints.
 dist=dijkstra(W,indices=free,limit=c['mls_radius_mm']);normal_goal=np.zeros_like(V);fits=[]
 for row,i in enumerate(free):
  dd=dist[row];ids=np.flatnonzero(np.isfinite(dd)&(dd>1e-8));normal=nv[i]
  if len(ids)<8:continue
  a=np.cross(normal,[0.,0.,1.]);a=np.cross(normal,[0.,1.,0.])if np.linalg.norm(a)<.25 else a;a/=np.linalg.norm(a);b=np.cross(normal,a);Q=(V[ids]-V[i]);h=Q@normal;u=Q@a/c['mls_radius_mm'];v=Q@b/c['mls_radius_mm'];X=np.c_[np.ones(len(ids)),u,v,u*u,u*v,v*v];w=dual[ids]*np.maximum(1-dd[ids]/c['mls_radius_mm'],0)**4*(1+4*dd[ids]/c['mls_radius_mm']);Xw=X*np.sqrt(w)[:,None];Yw=h*np.sqrt(w);reg=np.diag([1e-9,.001,.001,.015,.015,.015]);M=Xw.T@Xw+reg*np.maximum(np.sum(w),1.);qr=np.linalg.solve(M,Xw.T@Yw);cond=float(np.linalg.cond(M))
  if cond>c['max_mls_condition']:continue
  h0=float(np.clip(qr[0],-c['max_mls_normal_mm'],c['max_mls_normal_mm']));normal_goal[i]=h0*normal;fits.append((int(i),h0,cond,len(ids)))
 # Broad lower lateral taper as a directional anatomical prior, not a fitted
 # individualized width/depth. MLS supplies genuine normal-space curvature.
 mu=np.asarray(c['taper_center_abs_x_y_z_mm']);sd=np.asarray(c['taper_sigma_mm']);g=np.exp(-.5*np.sum(((np.c_[absx,y,z]-mu)/sd)**2,axis=1));taper=np.zeros_like(V);taper[:,0]=-c['taper_mm']*np.sign(x-c['center_x_mm'])*g;target=(normal_goal*c['mls_strength']+taper)*fade[:,None]
 # Use screened second-order graph field on displacement, not shrink-to-centroid.
 # Distinct geometry correction from pure width: MLS normal fit affects all axes.
 q=1./np.maximum(L0,c['min_edge_mm'])**2;adj=sparse.coo_matrix((np.r_[q,q],(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(len(V),len(V))).tocsr();Dg=np.asarray(adj.sum(1)).ravel();L=sparse.diags(Dg)-adj;Lr=sparse.diags(1/np.maximum(Dg,1e-12))@L;Z=sparse.eye(len(V),format='csr')+c['first_order']*Lr.T@Lr+c['second_order']*(Lr@Lr).T@(Lr@Lr);U=np.zeros_like(V)
 for k in range(3):U[free,k]=spsolve(Z[free][:,free].tocsc(),target[free,k])
 U*=fade[:,None];U[lock]=0.
 # Curvature-gradient trust correction. Penalize genuine new angular jumps
 # from the field, including the medial/lower buccal collar, while preserving
 # existing large anatomical bends. The differential of unit triangle normals
 # is computed on actual native faces (not shading normals). This is a single
 # iterative geometric optimization, not extra artistic alternatives.
 baseline_n=geom(V,TT)[1];ed=edges(TT);eligible=[(e,v)for e,v in ed.items()if len(v)==2 and np.any(~lock[TT[v]])];Fmap=np.full(len(V),-1,int);Fmap[free]=np.arange(len(free));history=[]
 def skew(a):return np.array([[0.,-a[2],a[1]],[a[2],0.,-a[0]],[-a[1],a[0],0.]])
 for iteration in range(c['gradient_iterations']):
  Q=V+U;AA,NN=geom(Q,TT);rows=[];cols=[];vals=[];rhs=[];n0=0
  for e,ij in eligible:
   i,j=ij;a0=baseline_n[i]-baseline_n[j];a1=NN[i]-NN[j];old=float(np.linalg.norm(a0));cur=float(np.linalg.norm(a1));old_ang=float(np.rad2deg(2*np.arcsin(min(1.,old/2))));cur_ang=float(np.rad2deg(2*np.arcsin(min(1.,cur/2))));allowed=old_ang+c['growth_target_deg']*(1. if old_ang<10 else .2)
   # Existing sharp bends are not flattened; only actual excess growth is
   # corrected, with a slight decrease target for long, already bent edges.
   if old_ang>c['sharp_edge_deg'] and np.linalg.norm(V[e[0]]-V[e[1]])>c['sharp_edge_min_mm']:allowed=old_ang-c['sharp_reduction_deg']
   if cur_ang<=allowed or cur<1e-9:continue
   target=a1*(2*np.sin(np.deg2rad(max(allowed,0.))/2)/cur);goal=target-a1;wgt=c['gradient_weight']*(1.+min(2.,max(0.,cur_ang-allowed)/5.));sc=np.sqrt(wgt);rhs.extend(goal*sc)
   for ti,sgn in ((i,1.),(j,-1.)):
    a,b,d=Q[TT[ti]];Pr=(np.eye(3)-np.outer(NN[ti],NN[ti]))/AA[ti]
    for v,dr in zip(TT[ti],(b-d,d-a,a-b)):
     if lock[v]:continue
     J=sgn*Pr@(-skew(dr))*fade[v]*sc
     for rr in range(3):
      for cc in range(3):rows.append(n0+rr);cols.append(3*Fmap[v]+cc);vals.append(J[rr,cc])
   n0+=3
  if not rhs:break
  J=sparse.coo_matrix((vals,(rows,cols)),shape=(n0,3*len(free))).tocsr();R=sparse.kron(Z[free][:,free],sparse.eye(3),format='csr');v=spsolve((R+J.T@J).tocsc(),J.T@np.asarray(rhs)).reshape(-1,3);v*=fade[free,None];mag=np.linalg.norm(v,axis=1);v*=np.minimum(1.,c['gradient_step_mm']/np.maximum(mag,1e-15))[:,None];U[free]+=v;history.append(dict(iteration=iteration+1,constrained_edges=n0//3,max_step_mm=float(np.max(np.linalg.norm(v,axis=1)))))
 U[lock]=0.;assert np.array_equal(U[f[seam[:,0]]],U[s[seam[:,1]]]);Aout={F:U[f]/1000.,S:U[s]/1000.};return Aout,dict(gradient_history=history,locked={F:np.flatnonzero(lock[f]).tolist(),S:np.flatnonzero(lock[s]).tolist()},free={F:int(np.count_nonzero(~lock[f])),S:int(np.count_nonzero(~lock[s]))},fit_count=len(fits),mls_normal_quantiles_mm=np.percentile([v[1]for v in fits],[0,5,50,95,100]).tolist(),component_max_mm={r:np.max(abs(d),axis=0).tolist()for r,d in [(F,U[f]),(S,U[s])]})

def evaluate(P,T,delta,c):
 out={};ok=True
 for r in ROLES:
  V=P[r];tri=T[r];d=delta[r];a,n=geom(V,tri);b,m=geom(V+d,tri);active=np.linalg.norm(d,axis=1)>1e-10;af=active[tri].any(1);rat=b/a;dot=np.einsum('ij,ij->i',m,n);adj=edges(tri);ed=np.asarray([e for e,rs in adj.items()if len(rs)==2 and af[rs].any()]);ll=np.asarray([adj[tuple(e)]for e in ed]);a0=np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',n[ll[:,0]],n[ll[:,1]]),-1,1)));a1=np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',m[ll[:,0]],m[ll[:,1]]),-1,1)));edge_len=np.linalg.norm(V[ed[:,0]]-V[ed[:,1]],axis=1)*1000;high=(a0>10)&(edge_len>3.);large=edge_len>10.;grow=a1-a0
  qual=min(rat[af])>=c['area_min'] and max(rat[af])<=c['area_max'] and min(dot[af])>=c['normal_dot_min'] and max(grow)<=c['max_dihedral_growth_deg'] and not np.any((a1>90)&(a0<=90));ok=ok and qual
  out[r]={'moved_vertices':int(active.sum()),'affected_triangles':int(af.sum()),'max_delta_mm':float(np.max(np.linalg.norm(d,axis=1))*1000),'component_mm':(np.max(abs(d),axis=0)*1000).tolist(),'area_min_max':[float(min(rat[af])),float(max(rat[af]))],'normal_dot_min':float(min(dot[af])),'max_dihedral_growth_deg':float(max(grow)),'all_active_dihedral_p95_old_new':[float(np.percentile(a0,95)),float(np.percentile(a1,95))],'old_sharp_edges_gt10_count':int(high.sum()),'old_sharp_p50_p95_old_new':[np.percentile(a0[high],[50,95]).tolist(),np.percentile(a1[high],[50,95]).tolist()],'long_edge_p95_old_new':[float(np.percentile(a0[large],95)),float(np.percentile(a1[large],95))],'quality_pass':bool(qual)}
 return bool(ok),out
