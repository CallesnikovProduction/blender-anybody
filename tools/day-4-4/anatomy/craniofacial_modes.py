"""Low-rank connected craniofacial plane articulation on a native unified carrier.

Generic solver. All centers, modes, bounds, and selected amplitudes are runtime
model-space configuration; no source image, registration or personal values
are embedded. The finite-element screen is evaluated over the whole carrier,
with exact locked vertices and geodesic smooth support. No normal assignment.
"""
from __future__ import annotations
import argparse,json,collections
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import factorized
from scipy.optimize import minimize

def smooth(t):
    t=np.clip(t,0.,1.);return t*t*t*(10+t*(-15+6*t))
def edges(T):
    E=collections.defaultdict(list)
    for i,t in enumerate(T):
        for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append(i)
    return E
def geom(P,T):
    q=P[T];n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);a=np.linalg.norm(n,axis=1);assert min(a)>1e-12
    return a,n/a[:,None]
def make_basis(P_m,T,locked_ids,c):
    P=np.asarray(P_m,float)*1000.;T=np.asarray(T,int);N=len(P);E=edges(T);x=P[:,0]-c['x_axis_mm'];y=P[:,1];z=P[:,2]
    lock=np.zeros(N,bool);lock[np.asarray(locked_ids,int)]=1
    for p in c.get('locks',[]):
        q=np.ones(N,bool)
        for axis,value in p.items():
            A={'abs_x':abs(x),'y':y,'z':z}[axis];q&=(A>=value[0])&(A<=value[1])
        lock|=q
    # Global processing envelope excludes hidden skull/neck and unrelated bust,
    # while the regional mode lobes and geodesic collar provide smooth fading.
    env=np.ones(N)
    for axis,(a,b,w) in c['envelope'].items():
        A={'abs_x':abs(x),'y':y,'z':z}[axis];env*=smooth((A-a)/w)*smooth((b-A)/w)
    lock|=env==0;free=np.flatnonzero(~lock)
    es=np.asarray(sorted(E),int);length=np.linalg.norm(P[es[:,0]]-P[es[:,1]],axis=1)
    G=sparse.coo_matrix((np.r_[length,length],(np.r_[es[:,0],es[:,1]],np.r_[es[:,1],es[:,0]])),shape=(N,N)).tocsr()
    dl=dijkstra(G,indices=np.flatnonzero(lock),min_only=True)
    fade=env*smooth(dl/c['lock_collar_mm']);fade[lock]=0
    area,norm=geom(P,T);mass=np.zeros(N);vn=np.zeros_like(P);lap=collections.defaultdict(float)
    for k in range(3):
        np.add.at(mass,T[:,k],area/6.)
        np.add.at(vn,T[:,k],norm*area[:,None])
        a,b,d=P[T[:,k]],P[T[:,(k+1)%3]],P[T[:,(k+2)%3]]
        cot=np.einsum('ij,ij->i',b-a,d-a)/area
        for e,w in zip(T[:,[(k+1)%3,(k+2)%3]],cot):lap[tuple(sorted(map(int,e)))]+=.5*float(w)
    vn/=np.maximum(np.linalg.norm(vn,axis=1)[:,None],1e-15)
    # Positive cotangent stiffness, clipped ONLY for conditioning of naturally
    # obtuse or thin inherited faces; use actual barycentric area for mass.
    w=np.asarray([max(c['cot_min'],min(c['cot_max'],lap[tuple(e)]))for e in es])
    ad=sparse.coo_matrix((np.r_[w,w],(np.r_[es[:,0],es[:,1]],np.r_[es[:,1],es[:,0]])),shape=(N,N)).tocsr()
    L=sparse.diags(np.asarray(ad.sum(1)).ravel())-ad
    M=sparse.diags(mass)
    H=M+c['gradient_length_mm']**2*L+c['bending_length_mm']**4*(L@sparse.diags(1/np.maximum(mass,1e-12))@L)
    # u=diag(fade)v. The C2 distance collar expressly limits local movement
    # next to hard locks rather than relying upon implicit pinned Dirichlet edges.
    Z=sparse.diags(fade)
    A=Z@H@Z + sparse.diags(c['screen_floor']*mass*(1-fade)**2+1e-12)
    solve=factorized(A[free][:,free].tocsc());basis=[];info=[]
    for mode in c['modes']:
        raw=np.zeros_like(P)
        for l in mode['lobes']:
            r=np.c_[abs(x),y,z]-np.asarray(l['center_mm']);g=np.exp(-.5*np.sum((r/np.asarray(l['sigma_mm']))**2,axis=1))
            d=np.tile(np.asarray(l['direction'],float),(N,1));d[:,0]*=np.sign(x)
            if l.get('normal_mix',0):
                d=(1-l['normal_mix'])*d+l['normal_mix']*vn*l.get('normal_sign',1.)
            d/=np.maximum(np.linalg.norm(d,axis=1)[:,None],1e-15)
            raw+=g[:,None]*d*l.get('weight',1.)
        raw*=fade[:,None];u=np.zeros_like(P)
        for k in range(3):u[free,k]=fade[free]*solve((Z@M@raw[:,k])[free])
        u[lock]=0.;peak=float(np.linalg.norm(u,axis=1).max());assert peak>1e-6
        u/=peak
        basis.append(u)
        active=np.linalg.norm(u,axis=1)>=.2
        info.append({'name':mode['name'],'raw_screen_peak':peak,'active_ge_0p2':int(active.sum()),'components_max_per_mm':np.max(abs(u),axis=0).tolist(),'peak_vertex_id':int(np.argmax(np.linalg.norm(u,axis=1))),'peak_xyz_mm':P[np.argmax(np.linalg.norm(u,axis=1))].tolist(),'active_z_minmax_mm':[float(min(z[active])),float(max(z[active]))]})
    B=np.asarray(basis)
    r=(B*np.sqrt(mass)[None,:,None]).reshape(len(B),-1);r/=np.linalg.norm(r,axis=1)[:,None]
    return B,lock,{'modes':info,'mode_gram':(r@r.T).tolist(),'mode_rank':int(np.linalg.matrix_rank(r,tol=1e-8)),'locked':int(lock.sum()),'free':int((~lock).sum())}

def assess(P,T,D_m,E,conf):
    D=np.asarray(D_m,float)*1000;P=np.asarray(P,float)*1000;A,N=geom(P,T);B,U=geom(P+D,T);af=(np.linalg.norm(D,axis=1)>1e-7)[T].any(1)
    pairs=np.asarray([v for v in E.values()if len(v)==2 and af[v].any()])
    def da(n):return np.degrees(np.arccos(np.clip(np.sum(n[pairs[:,0]]*n[pairs[:,1]],axis=1),-1,1)))
    a=da(N);b=da(U);r=B/A;dot=np.sum(N*U,axis=1)
    old=P[T];new=(P+D)[T];p=np.stack((old[:,1]-old[:,0],old[:,2]-old[:,0]),axis=2);q=np.stack((new[:,1]-new[:,0],new[:,2]-new[:,0]),axis=2)
    # In-plane principal singular values of actual affine triangle map. Use
    # Cholesky congruence of its two native metric tensors (not area alone).
    G=np.einsum('...ki,...kj->...ij',p,p);G2=np.einsum('...ki,...kj->...ij',q,q);C=np.linalg.inv(np.linalg.cholesky(G));s=np.sqrt(np.maximum(0,np.linalg.eigvalsh(C@G2@np.swapaxes(C,-1,-2))))
    mx=float(np.linalg.norm(D,axis=1).max())
    growth=float(np.max(b-a));ok=bool(r.min()>=conf['area_min'] and r.max()<=conf['area_max'] and dot.min()>=conf['normal_dot_min'] and s.min()>=conf['stretch_min'] and s.max()<=conf['stretch_max'] and growth<=conf['max_growth_deg'] and not np.any((b>90)&(a<=90)) and mx<=conf['max_delta_mm'])
    # Record exact changed worst geometric edges for honest interpretation.
    ep=[e for e,v in E.items()if len(v)==2 and af[v].any()];worst=np.argsort(b-a)[-10:][::-1]
    report={'ok':ok,'moved':int(np.count_nonzero(np.linalg.norm(D,axis=1)>1e-7)),'affected_triangles':int(af.sum()),'max_delta_mm':mx,'component_max_mm':np.max(abs(D),axis=0).tolist(),'area_minmax':[float(r.min()),float(r.max())],'normal_dot_min':float(dot.min()),'principal_minmax':[float(s.min()),float(s.max())],'max_dihedral_growth_deg':growth,'active_dihedral_p95_old_new':[float(np.percentile(a,95)),float(np.percentile(b,95))],'worst_edges':[{'edge':list(ep[i]),'before_deg':float(a[i]),'after_deg':float(b[i]),'growth_deg':float(b[i]-a[i])}for i in worst]}
    return ok,report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--basis',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    z=np.load(a.native);c=json.loads(a.config.read_text());P=z['P'];T=z['T'];E=edges(T);B,lock,r=make_basis(P,T,z['protected_vertices'],c);np.savez_compressed(a.basis,basis=B/1000.,locked=np.flatnonzero(lock))
    amp=np.asarray(c['prior_amplitudes_mm'],float);r['individual_prior']={}
    for i,v in enumerate(amp):
        _,d=assess(P,T,B[i]*v/1000,E,c);r['individual_prior'][c['modes'][i]['name']]=d
    _,r['joint_prior']=assess(P,T,np.einsum('i,ijk->jk',amp,B)/1000,E,c)
    a.report.write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':main()
