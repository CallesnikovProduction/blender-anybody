"""Editable, skin-only lower orbital pad. A physical capsule keep-out is
constructed from the actual all-pose swept native triangle AABBs, never merely
from attachment vertices. Individual targets/configurations are external."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from perioral_reconstruction import F,edges,quality,smooth,lobe

LAYERS=('Scalp • strand groom','Brows • strand groom','Lashes • strand groom')
def read_groom(a,r):
    n=a[r+'__counts'];assert len(n) and np.all(n==n[0]);p=a[r+'__attr__position'].reshape(len(n),int(n[0]),3)*1000.;rad=a[r+'__attr__radius'].reshape(p.shape[:2])*1000.
    return p,rad

def capsule_aabb(a):
    lo=[];hi=[]
    for r in LAYERS:
        p,rad=read_groom(a,r);w=np.maximum(rad[:,:-1],rad[:,1:])[...,None];lo.append((np.minimum(p[:,:-1],p[:,1:])-w-.0002).reshape(-1,3));hi.append((np.maximum(p[:,:-1],p[:,1:])+w+.0002).reshape(-1,3))
    return np.concatenate(lo),np.concatenate(hi)

def swept_blockers(Ps,T,parents,maxmove_y,Lo,Hi):
    # The union of all actual sampled native legacy poses, plus a conservative
    # enlarged Y interval for the entire eventual continuous dose segment.
    G=np.asarray([P[T[parents]] for P in Ps]);ql=G.min((0,2));qh=G.max((0,2));ql[:,1]-=maxmove_y;qh[:,1]+=maxmove_y
    biglo=ql.min(0);bighi=qh.max(0);ids=np.flatnonzero(np.all((Lo<=bighi)&(Hi>=biglo),axis=1))
    blocked=np.zeros(len(parents),bool)
    for i in range(0,len(ids),256):
        J=ids[i:i+256];blocked|=np.any(np.all((Lo[J,None,:]<=qh[None])&(Hi[J,None,:]>=ql[None]),axis=2),axis=0)
    return parents[blocked],len(ids)

def make(a,c):
    P=a[F+'__P']*1000.;T=a[F+'__T'];M=a[F+'__M'];Ps=[a[F+'__state_'+str(k)+'__P']*1000 for k in range(c['expected_states'])]
    E=edges(T);ee=np.asarray(sorted(E));ep=np.asarray([E[tuple(e)] for e in ee if len(E[tuple(e)])==2]);x,y,z=P.T
    lock=set(T[M!=0].ravel())|set(T[a[F+'__external_contact_parents']].ravel());target=np.zeros_like(x);meridians={}
    for k in a.files:
        if k.startswith(F+'__group__E24 '):lock.update(np.flatnonzero(a[k]>0))
        if k.endswith('__attr__d33_attach_triangle'):lock.update(T[np.asarray(a[k],int)].ravel())
    for e in E:
        if len(E[e])==1:lock.update(e)
    # All true fold and lash host parents exact, including any deforming
    # old contact vertex. A1 begins below the distal lower-lash envelope.
    for side,sign in (('R',-1),('L',1)):
        names=[F+'__group__E24 '+side+' | '+u for u in ('rim','first_exterior')]
        ids=np.flatnonzero(a[names[0]]>0);q=P[ids];xx=sign*q[:,0]
        # Rim is a closed chart; its lower path is selected from the two
        # graph routes, then strictly monotone station interpolation.
        g={}
        for i in ids:g[int(i)]=[]
        for e in E:
            if e[0] in g and e[1] in g:g[e[0]].append(e[1]);g[e[1]].append(e[0])
        assert all(len(g[i])==2 for i in g)
        a0=int(ids[np.argmin(xx)]);b0=int(ids[np.argmax(xx)]);paths=[]
        for first in g[a0]:
            path=[a0];prev=a0;j=first
            while j!=b0:
                assert j not in path;path.append(j);nxt=[k for k in g[j] if k!=prev];assert len(nxt)==1;prev,j=j,nxt[0]
            paths.append(path+[b0])
        low=min(paths,key=lambda v:np.mean(P[v,2]));v=P[low];ix=np.argsort(sign*v[:,0]);v=v[ix];u0=sign*v[:,0];assert np.all(np.diff(u0)>0)
        cx=(u0.min()+u0.max())*.5;rx=(u0.max()-u0.min())*.5;u=(sign*x-cx)/rx
        xp=np.clip(sign*x,u0.min()+.1,u0.max()-.1);rz=PchipInterpolator(u0,v[:,2])(xp);h=rz-z
        lat=1-smooth((abs(u)-c['lateral_full'])/(c['lateral_limit']-c['lateral_full']))
        ant=smooth((c['posterior_limit_mm']-y)/c['depth_fade_mm'])
        # A gentle continuous lower cushion, with broad taper into cheek;
        # no narrow dark groove or pigment/normal intervention.
        target-=c['pad_forward_mm']*lobe(h,*c['pad_h_mm'])*lat*ant
        meridians[side]={'lower_path':low,'center_x_mm':float(cx*sign),'center_z_mm':float(PchipInterpolator(u0,v[:,2])(cx))}
    pre=np.flatnonzero(np.any(abs(target[T])>0,axis=1));lo,hi=capsule_aabb(a);blocked,segc=swept_blockers(Ps,T,pre,c['pad_forward_mm'],lo,hi);lock.update(T[blocked].ravel());L=np.asarray(sorted(lock),int)
    lens=np.linalg.norm(P[ee[:,1]]-P[ee[:,0]],axis=1);ii=np.r_[ee[:,0],ee[:,1]];jj=np.r_[ee[:,1],ee[:,0]]
    G=coo_matrix((np.r_[lens,lens],(ii,jj)),shape=(len(P),len(P))).tocsr();dist=dijkstra(G,indices=L,min_only=True);target*=smooth(dist/c['lock_fade_mm']);target[L]=0
    D=np.zeros_like(P);D[:,1]=target;assert not np.any(D[L]);used=np.flatnonzero(np.any(D[T]!=0,axis=(1,2)));block2,_=swept_blockers(Ps,T,used,c['pad_forward_mm'],lo,hi);assert not len(block2)
    # Strict shape sweep uses actual native inherited P at each dose.
    uniq=list({p.tobytes():p for p in Ps}.values());rows=[]
    for scale in c['trust_scales']:
        Q=D*scale;vs=[quality(p,T,Q*d,ep,c) for p in uniq for d in c['test_values']]
        qq={k:(max(q[k] for q in vs) if k in ('max_area','max_principal','growth_deg','new_over90') else min(q[k] for q in vs))for k in vs[0] if k!='pass'}
        row={'scale':scale,'max_forward_mm':float(-Q[:,1].min()),'quality':qq,'pass':all(q['pass'] for q in vs)};rows.append(row)
        if row['pass'] and row['max_forward_mm']>=c['minimum_forward_mm']:
            D=Q;break
    else:return None,L,{'decision':'HOLD','scales':rows,'groom_blocked_parents':blocked.tolist(),'meridians':meridians}
    return D/1000.,L,{'decision':'MODEL_PASS','scales':rows,'quality_state_count':len(uniq)*len(c['test_values']),'max_forward_mm':float(-D[:,1].min()),'moved_v':int(np.count_nonzero(D[:,1])),'moved_gt_0p05mm':int(np.count_nonzero(abs(D[:,1])>.05)),'affected_parents':used.tolist(),'groom_blocked_parents':blocked.tolist(),'groom_broadphase_segments':segc,'all_changed_triangle_sweeps_capsule_aabb_disjoint':True,'meridians':meridians,'scope':'Model-only sampled states; actual native and eye-ray visual verification needed.'}

def main():
    p=argparse.ArgumentParser()
    for k in ('native','config','field','report'):p.add_argument('--'+k,required=True)
    a=p.parse_args();D,L,r=make(np.load(a.native),json.load(open(a.config)));Path(a.report).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ('affected_parents','groom_blocked_parents','meridians')},indent=2),flush=True)
    if D is not None:np.savez_compressed(a.field,delta=D,locked=L,affected_parents=np.array(r['affected_parents']))
if __name__=='__main__':main()
