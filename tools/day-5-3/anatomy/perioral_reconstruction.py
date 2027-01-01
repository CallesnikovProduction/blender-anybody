"""Sectional lip-body geometry, not a material or expression edit.

Uses native material-boundary stations as a smooth chart, preserving the
actual oral seam and central feature/attachment graph. Configuration is external.
"""
from __future__ import annotations
import argparse,collections,json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix,diags,eye
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
F='FaceFit and folded lid margins'

def smooth(v):
    u=np.clip(v,0.,1.);return u**3*(10+u*(-15+6*u))
def lobe(v,lo,peak,hi):
    return smooth((v-lo)/(peak-lo))*smooth((hi-v)/(hi-peak))
def edges(T):
    E=collections.defaultdict(list)
    for j,t in enumerate(T):
        for a,b in zip(t,np.roll(t,-1)):
            E[tuple(sorted((int(a),int(b))))].append(j)
    return E
def geom(P,T):
    Q=P[T];N=np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]);A=np.linalg.norm(N,axis=1)
    return A,N/A[:,None]
def quality(P,T,D,ep,c):
    Q=P[T];V=(P+D)[T];A,N=geom(P,T);B,X=geom(P+D,T)
    U=np.stack((Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]),axis=2);W=np.stack((V[:,1]-V[:,0],V[:,2]-V[:,0]),axis=2)
    G=U.transpose(0,2,1)@U;H=W.transpose(0,2,1)@W;K=np.linalg.inv(np.linalg.cholesky(G));sv=np.sqrt(np.maximum(0,np.linalg.eigvalsh(K@H@K.transpose(0,2,1))))
    angle=lambda n:np.degrees(np.arccos(np.clip((n[ep[:,0]]*n[ep[:,1]]).sum(1),-1,1)))
    a,b=angle(N),angle(X);q={'min_area':float(min(B/A)),'max_area':float(max(B/A)),'min_dot':float(min((N*X).sum(1))),'min_principal':float(sv.min()),'max_principal':float(sv.max()),'growth_deg':float(max(b-a)),'new_over90':int(sum((b>90)&(a<=90)))}
    q['pass']=bool(q['min_area']>=c['area_min'] and q['max_area']<=c['area_max'] and q['min_dot']>=c['normal_dot_min'] and q['min_principal']>=c['stretch_min'] and q['max_principal']<=c['stretch_max'] and q['growth_deg']<=c['max_growth_deg'] and not q['new_over90'])
    return q
def atlas(P,T,M,E,c):
    curves={}
    for name,pair,endpts in [('outer',(0,1),c['outer_commissure_ids']),('seam',(1,2),c['seam_commissure_ids'])]:
        g=collections.defaultdict(list)
        for e,fs in E.items():
            if len(fs)==2 and set(M[fs])==set(pair):
                g[e[0]].append(e[1]);g[e[1]].append(e[0])
        assert all(len(ns)==2 for ns in g.values())
        a,b=endpts;paths=[]
        for first in g[a]:
            prev=a;j=first;path=[a]
            while j!=b:
                assert j not in path
                path.append(j);nexts=[k for k in g[j] if k!=prev];assert len(nexts)==1;prev,j=j,nexts[0]
            paths.append(path+[b])
        upper,lower=sorted(paths,key=lambda p:np.mean(P[p,2]),reverse=True)
        for side,ids in [('upper',upper),('lower',lower)]:
            pp=P[ids];ix=np.argsort(pp[:,0]);pp=pp[ix];assert np.all(np.diff(pp[:,0])>0)
            curves[name,side]=(PchipInterpolator(pp[:,0],pp[:,2],extrapolate=False),pp[0,0],pp[-1,0],ids)
    return curves
def model(native,old,c):
    P=native[F+'__P']*1000.;T=native[F+'__T'];M=old[F+'__M'];n=len(P)
    assert np.array_equal(native[F+'__P'],old[F+'__P']) and np.array_equal(T,old[F+'__T'])
    E=edges(T);ee=np.array(sorted(E));ep=np.array([E[tuple(e)] for e in ee if len(E[tuple(e)])==2])
    chart=atlas(P,T,M,E,c);uu=chart['outer','upper'];ll=chart['outer','lower'];su=chart['seam','upper'];sl=chart['seam','lower']
    lo=max(u[1] for u in chart.values());hi=min(u[2] for u in chart.values());cx=.5*(lo+hi);half=.5*(hi-lo)
    x,y,z=P.T;xp=np.clip(x,lo+c['chart_end_margin_mm'],hi-c['chart_end_margin_mm']);lateral=1-smooth((abs(x-cx)/half-c['lateral_full_fraction'])/(c['lateral_limit_fraction']-c['lateral_full_fraction']))
    anterior=smooth((c['posterior_limit_mm']-y)/c['anterior_fade_mm']);weight=lateral*anterior
    top=uu[0](xp);bot=ll[0](xp);up=su[0](xp);down=sl[0](xp);assert np.all(top>up) and np.all(bot<down)
    u=(z-up)/(top-up);v=(down-z)/(down-bot);h=bot-z
    # Positive means posterior displacement (depth axis only). The upper
    # border is eased back slightly while the mid-body becomes convex;
    # the lower body crest rises nearer the sealed slit, with broad
    # labiomental/chin support below the old border; no vertical shortening.
    lobes=np.stack((-lobe(u,*c['upper_body_chart']),lobe(u,*c['upper_border_chart']),-lobe(v,*c['lower_body_chart']),lobe(h,*c['sublip_mm']),-lobe(h,*c['chin_mm'])),axis=1)*weight[:,None]
    target=lobes@np.asarray(c['amplitudes_mm'])
    lock=set(T[M==2].ravel())|set(T[old[F+'__external_contact_parents']].ravel())
    # Native eye groups, all groom parents, all inherited boundaries.
    for k in old.files:
        if k.startswith(F+'__group__E24 '):lock.update(np.flatnonzero(old[k]>0))
        if k.endswith('__attr__d33_attach_triangle'):lock.update(T[old[k]].ravel())
    for e in E:
        if len(E[e])==1:lock.update(e)
    lock.update(np.flatnonzero((weight<=0)|(z>=c['superior_limit_mm'])|(z<=c['inferior_limit_mm'])))
    lock.update(c['outer_commissure_ids']+c['seam_commissure_ids'])
    L=np.array(sorted(lock),int);target[L]=0
    lens=np.linalg.norm(P[ee[:,1]]-P[ee[:,0]],axis=1);ii=np.r_[ee[:,0],ee[:,1]];jj=np.r_[ee[:,1],ee[:,0]]
    G=coo_matrix((np.r_[lens,lens],(ii,jj)),shape=(n,n)).tocsr();dist=dijkstra(G,indices=L,min_only=True)
    target*=smooth(dist/c['lock_fade_mm'])
    # A screened graph bend smooths sampled native sections without
    # changing the designed material chart or any protected station.
    free=np.flatnonzero((np.max(abs(lobes),axis=1)>1e-10)&~np.isin(np.arange(n),L))
    W=coo_matrix((np.r_[1/lens,1/lens],(ii,jj)),shape=(n,n)).tocsr()
    A=eye(n)-diags(1/np.maximum(np.asarray(W.sum(1)).ravel(),1e-12))@W;B=A[:,free]
    D=np.zeros_like(P);D[free,1]=spsolve(eye(len(free))+c['bend_weight']*(B.T@B),target[free])
    assert not np.any(D[L]) and not np.any(D[:,[0,2]])
    states=[old[F+'__state_'+str(k)+'__P']*1000 for k in range(c['expected_states'])];unique=list({p.tobytes():p for p in states}.values());rows=[]
    for scale in c['trust_scales']:
        ds=D*scale;qs=[quality(p,T,ds*v,ep,c) for p in unique for v in c['test_values']]
        q={k:(max(r[k] for r in qs) if k in ('max_area','max_principal','growth_deg','new_over90') else min(r[k] for r in qs)) for k in qs[0] if k!='pass'}
        row={'scale':scale,'quality':q,'pass':all(r['pass'] for r in qs),'move_forward_mm':float(-ds[:,1].min()),'move_back_mm':float(ds[:,1].max())};rows.append(row)
        if row['pass'] and row['move_forward_mm']>=c['minimum_forward_mm']:
            selected=ds;break
    else: return None,L,{'decision':'HOLD','scales':rows,'chart':{str(k):v[3] for k,v in chart.items()}}
    D=selected;affected=np.flatnonzero(np.any(D[T]!=0,axis=(1,2)));assert not np.any(D[L])
    r={'decision':'MODEL_PASS','scales':rows,'chart':{str(k):v[3] for k,v in chart.items()},'unique_states':len(unique),'state_sweep':len(unique)*len(c['test_values']),'max_move_mm':float(abs(D[:,1]).max()),'moved_v':int(np.count_nonzero(D[:,1])),'moved_v_gt_0p05mm':int(np.count_nonzero(abs(D[:,1])>.05)),'affected_parents':affected.tolist(),'affected_material_counts':{str(k):int(np.count_nonzero(M[affected]==k)) for k in np.unique(M)},'locked_v':len(L),'lateral_chart_center_halfwidth_mm':[cx,half],'scope':'Model-derived Y-only, no individual measurement or new expression.'}
    return D/1000.,L,r

def main():
    p=argparse.ArgumentParser()
    for name in ('native','legacy','config','out','report'):p.add_argument('--'+name,required=True)
    a=p.parse_args();c=json.load(open(a.config));D,L,r=model(np.load(a.native),np.load(a.legacy),c)
    Path(a.report).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ('affected_parents','chart')},indent=2),flush=True)
    if D is not None:np.savez_compressed(a.out,delta=D,locked=L,affected_parents=np.asarray(r['affected_parents']))
if __name__=='__main__': main()
