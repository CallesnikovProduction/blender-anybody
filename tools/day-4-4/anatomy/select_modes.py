"""Choose one connected field using actual native cross-sections and
strict geometric constraints. Config selects model hypotheses, not image fit."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from craniofacial_modes import edges,geom,assess
def sample_y(P,T,sample_xz):
    # Exact front surface of the triangulated carrier at model-space X,Z:
    # solve barycentric coordinates in the XZ projection, with no smoothing.
    Q=P[T];A=Q[:,0][:,[0,2]];U=Q[:,1][:,[0,2]]-A;V=Q[:,2][:,[0,2]]-A;det=U[:,0]*V[:,1]-U[:,1]*V[:,0];out=[]
    for x,z in sample_xz:
        rhs=np.array([x,z])-A
        b=np.divide(rhs[:,0]*V[:,1]-rhs[:,1]*V[:,0],det,out=np.full(len(T),np.nan),where=abs(det)>1e-10)
        d=np.divide(U[:,0]*rhs[:,1]-U[:,1]*rhs[:,0],det,out=np.full(len(T),np.nan),where=abs(det)>1e-10)
        ok=(b>=-1e-8)&(d>=-1e-8)&(b+d<=1+1e-8);assert np.any(ok),(x,z)
        y=(Q[:,0,1]+b*(Q[:,1,1]-Q[:,0,1])+d*(Q[:,2,1]-Q[:,0,1]));out.append(np.min(y[ok]))
    return np.asarray(out)
def solve(P_m,T,F,B_m,conf):
    P=P_m*1000;B=B_m*1000.;E=edges(T);A,N=geom(P,T);pairs=np.asarray([v for v in E.values() if len(v)==2])
    def ang(n):return np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',n[pairs[:,0]],n[pairs[:,1]]),-1,1)))
    a0=ang(N)
    xy=np.asarray(conf['section_sample_xz_mm']);sy0=sample_y(P,F,xy);S=np.asarray(conf['section_relationship_matrix'],float);rel0=S@sy0
    target=np.asarray(conf['amplitude_target_mm']);lo=np.asarray(conf['amplitude_bounds_mm'])[:,0];hi=np.asarray(conf['amplitude_bounds_mm'])[:,1];w=np.asarray(conf['amplitude_penalty'])
    active=hi>lo;fixed=lo.copy()
    def full(v):
        q=fixed.copy();q[active]=v;return q
    def physical(v):
        aa=full(v);D=np.einsum('i,ijk->jk',aa,B);p=P+D;ar,no=geom(p,T);ratio=ar/A;dot=np.sum(N*no,axis=1);growth=ang(no)-a0;mx=np.linalg.norm(D,axis=1).max()
        # Numeric selection includes a small reserved margin for native
        # float and old expression variations. Final native never relaxes gates.
        return np.r_[conf['area_min']-.0-ratio,ratio-conf['area_max'],conf['normal_dot_min']-dot,growth-conf['selection_growth_deg'],mx-conf['max_delta_mm']]
    def obj(v):
        a=full(v);D=np.einsum('i,ijk->jk',a,B);sy=sample_y(P+D,F,xy);gain=rel0-S@sy
        return -np.mean(gain)+np.sum(w*(a-target)**2)
    sol=minimize(obj,np.clip(target[active],lo[active],hi[active]),method='SLSQP',bounds=list(zip(lo[active],hi[active])),constraints=[{'type':'ineq','fun':lambda v:-physical(v)}],options={'ftol':1.e-9,'maxiter':65})
    assert sol.success and max(physical(sol.x))<1.e-5,(sol.message,max(physical(sol.x)))
    aa=full(sol.x);D=np.einsum('i,ijk->jk',aa,B);sy=sample_y(P+D,F,xy);gain=rel0-S@sy
    ok,report=assess(P_m,T,D/1000,E,conf);report.update({'amplitudes_mm':aa.tolist(),'section_samples_xz_mm':xy.tolist(),'section_y_old_new_mm':list(zip(sy0.tolist(),sy.tolist())),'relation_old_new_mm':list(zip(rel0.tolist(),(S@sy).tolist())),'relation_gain_mean_mm':float(np.mean(gain)),'relation_gain_min_mm':float(np.min(gain)),'solver_success':bool(sol.success)})
    assert ok and np.mean(gain)>=conf['min_relationship_gain_mm'],report
    return D/1000,report
def main():
    p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--basis',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    n=np.load(a.native);b=np.load(a.basis);c=json.loads(a.config.read_text());P=n['P'];T=n['T'];F=T[n['old_face_triangles']]
    D,r=solve(P,T,F,b['basis'],c);assert np.all(D[b['locked']]==0);np.savez_compressed(a.out,delta=D,locked=b['locked']);a.report.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
if __name__=='__main__':main()
