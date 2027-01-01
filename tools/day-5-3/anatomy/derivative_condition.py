"""One derivative-conditioned sectional solve.
The objective is the same frozen lip-depth target, not a new expression.
The alternate parameterization expands chart support and selects smooth
continuous basis coefficients against actual inherited-state triangle strain,
normal and hinge limits. No normal editing.
"""
from __future__ import annotations
from pathlib import Path
from math import comb
import json,argparse
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import perioral_reconstruction as p

def compact_bernstein(t,j,degree):
    a=np.clip(t,0.,1.)
    peak=j/degree
    return a**j*(1-a)**(degree-j)/(peak**j*(1-peak)**(degree-j))

def solve(cur,old,c,opt):
    F=p.F;P=cur[F+'__P']*1000.;T=cur[F+'__T'];M=old[F+'__M'];n=len(P)
    assert np.array_equal(cur[F+'__P'],old[F+'__P']) and np.array_equal(T,old[F+'__T'])
    E=p.edges(T);ee=np.array(sorted(E));ep=np.array([E[tuple(e)] for e in ee if len(E[tuple(e)])==2])
    C=p.atlas(P,T,M,E,c);lo=max(v[1] for v in C.values());hi=min(v[2] for v in C.values());cx=(lo+hi)/2;half=(hi-lo)/2
    x,y,z=P.T;xp=np.clip(x,lo+c['chart_end_margin_mm'],hi-c['chart_end_margin_mm']);lat=1-p.smooth((abs(x-cx)/half-c['lateral_full_fraction'])/(c['lateral_limit_fraction']-c['lateral_full_fraction']))
    w=lat*p.smooth((c['posterior_limit_mm']-y)/c['anterior_fade_mm'])
    top=C['outer','upper'][0](xp);bot=C['outer','lower'][0](xp);up=C['seam','upper'][0](xp);down=C['seam','lower'][0](xp);u=(z-up)/(top-up);v=(down-z)/(down-bot);h=bot-z
    target=np.stack((-p.lobe(u,*c['upper_body_chart']),p.lobe(u,*c['upper_border_chart']),-p.lobe(v,*c['lower_body_chart']),p.lobe(h,*c['sublip_mm']),-p.lobe(h,*c['chin_mm'])),axis=1)@np.asarray(c['amplitudes_mm'])
    lock=set(T[M==2].ravel())|set(T[old[F+'__external_contact_parents']].ravel())
    for k in old.files:
        if k.startswith(F+'__group__E24 '):lock.update(np.flatnonzero(old[k]>0))
        if k.endswith('__attr__d33_attach_triangle'):lock.update(T[old[k]].ravel())
    for e in E:
        if len(E[e])==1:lock.update(e)
    lock.update(np.flatnonzero((w<=0)|(z>=c['superior_limit_mm'])|(z<=c['inferior_limit_mm'])))
    lock.update(c['outer_commissure_ids']+c['seam_commissure_ids']);L=np.array(sorted(lock),int)
    lens=np.linalg.norm(P[ee[:,1]]-P[ee[:,0]],axis=1);ii=np.r_[ee[:,0],ee[:,1]];jj=np.r_[ee[:,1],ee[:,0]]
    G=coo_matrix((np.r_[lens,lens],(ii,jj)),shape=(n,n)).tocsr();dist=dijkstra(G,indices=L,min_only=True)
    w*=p.smooth(dist/c['lock_fade_mm']);w[L]=0;target*=w
    # C2 continuous over its complete station chart. Broad, overlapping
    # meridians let the constrained solution change derivative, not scale
    # every motion by the same factor. Skin continuation is original scope.
    basis=[]
    for t,lim in ((u,opt['upper_chart_extent']),(v,opt['lower_chart_extent'])):
        for j in opt['bernstein_inner_indices']:
            basis.append(compact_bernstein(t/lim,j,opt['bernstein_degree']))
    basis.extend((p.lobe(h,*c['sublip_mm']),p.lobe(h,*c['chin_mm'])))
    B=np.asarray(basis).T*w[:,None];assert not np.any(B[L])
    free=np.flatnonzero(np.any(B!=0,axis=1));affected=np.flatnonzero(np.isin(T,free).any(1));edges_affected=np.flatnonzero(np.isin(ep,affected).any(1));subtri=np.unique(np.r_[affected,ep[edges_affected].ravel()]);emap=np.full(len(T),-1,int);emap[subtri]=np.arange(len(subtri));local_edges=emap[ep[edges_affected]]
    st=[old[F+'__state_'+str(k)+'__P']*1000 for k in range(c['expected_states'])]
    # Deduplicate actual local coordinates, never silently omit a pose;
    # independent complete legacy sweep below still enumerates each.
    states=list({s[np.unique(T[subtri])].tobytes():s for s in st}.values())
    base=np.asarray([s[T[subtri]] for s in states])
    U=np.stack((base[:,:,1]-base[:,:,0],base[:,:,2]-base[:,:,0]),axis=-1)
    C0=np.cross(U[:,:,:,0],U[:,:,:,1]);a0=np.linalg.norm(C0,axis=2);N=C0/a0[:,:,None]
    K=np.linalg.inv(np.linalg.cholesky(U.transpose(0,1,3,2)@U))
    Ang0=np.degrees(np.arccos(np.clip((N[:,local_edges[:,0]]*N[:,local_edges[:,1]]).sum(2),-1,1)))
    def measure(q):
        d=B@q;W=U.copy();dv=d[T[subtri]]
        W[:,:,1,0]+=dv[:,1]-dv[:,0];W[:,:,1,1]+=dv[:,2]-dv[:,0]
        C1=np.cross(W[:,:,:,0],W[:,:,:,1]);area=np.linalg.norm(C1,axis=2);X=C1/np.maximum(area[:,:,None],1e-20)
        dot=(X*N).sum(2)
        H=W.transpose(0,1,3,2)@W;A=K@H@K.transpose(0,1,3,2);tr=A[:,:,0,0]+A[:,:,1,1]
        disc=np.sqrt(np.maximum((A[:,:,0,0]-A[:,:,1,1])**2+4*A[:,:,0,1]**2,0))
        svlo=np.sqrt(np.maximum((tr-disc)/2,0));svhi=np.sqrt(np.maximum((tr+disc)/2,0))
        ang=np.degrees(np.arccos(np.clip((X[:,local_edges[:,0]]*X[:,local_edges[:,1]]).sum(2),-1,1)))
        # Exact minima and maxima per inherited region, constrained at
        # endpoints. The subsequent all-state sweep is authoritative.
        return np.column_stack((np.min(area/a0,axis=1),np.max(area/a0,axis=1),np.min(dot,axis=1),np.min(svlo,axis=1),np.max(svhi,axis=1),np.max(ang-Ang0,axis=1),np.max(np.where(Ang0<=90,ang,-180),axis=1)))
    limits=np.asarray(opt['interior_limits']);sign=np.asarray([1,-1,1,1,-1,-1,-1])
    def constraint(q): return ((measure(q)-limits[None,:])*sign[None,:]).ravel()
    # Area weighting prevents dense microscopic triangles numerically
    # dominating broad physical meridians.
    ar,_=p.geom(P,T);mass=np.zeros(n);np.add.at(mass,T.ravel(),np.repeat(ar/3,3))
    mass=mass[free];mass/=mass.sum();L2=B[free];tg=target[free]
    def fn(q):
        e=L2@q-tg
        return float(np.sum(mass*e*e)+opt['coefficient_regularizer']*(q@q))
    def jac(q):
        e=L2@q-tg
        return 2*L2.T@(mass*e)+2*opt['coefficient_regularizer']*q
    # Exact all-local-state constraints; zero is known feasible. Finite
    # difference operates on the small coefficient vector, never one
    # free parameter per densely subdivided vertex.
    q0=np.zeros(B.shape[1]);print('condition setup',len(free),len(subtri),len(states),B.shape[1],fn(q0),flush=True)
    iterations=[]
    def cb(q):
        v=constraint(q);iterations.append([float(fn(q)),float(v.min()),float(-(B@q).min())])
        if len(iterations)%5==0:print('condition iteration',len(iterations),iterations[-1],flush=True)
    bounds=[(-opt['coefficient_bound_mm'],opt['coefficient_bound_mm'])]*len(q0)
    res=minimize(fn,q0,jac=jac,bounds=bounds,constraints={'type':'ineq','fun':constraint},method='SLSQP',callback=cb,options={'maxiter':opt['maxiter'],'ftol':opt['ftol'],'eps':opt['difference_step']})
    D=np.zeros_like(P);D[:,1]=B@res.x
    # Actual curve continuity metric: central upper mid body should
    # advance relative to native upper vermilion border, and lower near
    # slit body relative to its original low crest. Report native station
    # differences, not subjective similarity.
    ids=opt['section_station_ids'];sections={str(i):{'old_y_mm':float(P[i,1]),'old_z_mm':float(P[i,2]),'new_y_mm':float(P[i,1]+D[i,1])} for i in ids}
    allq=[p.quality(s,T,D*l,ep,c) for s in st for l in c['test_values']]
    q={k:(max(r[k] for r in allq) if k in ('max_area','max_principal','growth_deg','new_over90') else min(r[k] for r in allq)) for k in allq[0] if k!='pass'}
    actual_max=float(-D[:,1].min());gain=float(D[opt['upper_border_id'],1]-D[opt['upper_body_id'],1])
    # Keep a significant physical change AND shape-relation improvement.
    decision=bool(all(r['pass'] for r in allq) and actual_max>=c['minimum_forward_mm'] and gain>=opt['minimum_upper_relative_rounding_mm'] and not np.any(D[L]))
    r={'decision':'MODEL_PASS' if decision else 'HOLD','optimizer_success':bool(res.success),'optimizer_message':str(res.message),'iterations':int(res.nit),'initial_objective':fn(q0),'final_objective':float(res.fun),'local_constraint_min':float(constraint(res.x).min()),'coefficients':res.x.tolist(),'history':iterations,'max_forward_mm':actual_max,'max_back_mm':float(D[:,1].max()),'upper_body_vs_border_forward_gain_mm':gain,'sections':sections,'quality':q,'state_sweep':len(allq),'local_state_count':len(states),'moved_vertices_gt_0p05mm':int(np.count_nonzero(abs(D[:,1])>.05)),'affected_parents':np.flatnonzero(np.any(D[T]!=0,axis=(1,2))).tolist(),'locked_vertices':len(L)}
    return D/1000.,L,r
def main():
    z=argparse.ArgumentParser()
    for k in ('native','legacy','config','conditioning','out','report'):z.add_argument('--'+k,required=True)
    a=z.parse_args();D,L,r=solve(np.load(a.native),np.load(a.legacy),json.load(open(a.config)),json.load(open(a.conditioning)))
    Path(a.report).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ('history','affected_parents')},indent=2),flush=True)
    if r['decision']=='MODEL_PASS':np.savez_compressed(a.out,delta=D,locked=L,affected_parents=np.array(r['affected_parents']))
if __name__=='__main__':main()
