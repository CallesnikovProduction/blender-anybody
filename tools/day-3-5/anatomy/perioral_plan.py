"""Model-only conforming perioral local refinement and screened depth fairing."""
import numpy as np, collections, heapq, json, hashlib
from pathlib import Path
from scipy import sparse
from scipy.sparse.linalg import spsolve

def edges(T):
    e=collections.defaultdict(list)
    for i,t in enumerate(T):
        for a,b in zip(t,np.roll(t,-1)): e[tuple(sorted((int(a),int(b))))].append(i)
    return e

def geometry(P,T):
    X=P[T];N=np.cross(X[:,1]-X[:,0],X[:,2]-X[:,0]);A=np.linalg.norm(N,axis=1)
    return A,N/np.maximum(A[:,None],1e-30)

def quality(P,ts):
    X=P[np.array(ts)];a=np.linalg.norm(np.cross(X[:,1]-X[:,0],X[:,2]-X[:,0]),axis=1)
    l=np.sum(np.linalg.norm(np.roll(X,-1,axis=1)-X,axis=2)**2,axis=1)
    return np.min(2*np.sqrt(3)*a/np.maximum(l,1e-30))

def plan(P_m,T,M,c):
    P=np.asarray(P_m)*1000.;T=np.asarray(T,dtype=int);M=np.asarray(M,dtype=int);n0=len(P);f0=len(T);E=edges(T)
    seed=set(np.where(M>0)[0]);lip=np.unique(T[list(seed)].ravel());lo=P[lip].min(0);hi=P[lip].max(0);margin=c['x_margin_mm'];zlo=lo[2]-c['lower_margin_mm'];zhi=hi[2]+c['upper_margin_mm'];yhi=hi[1]+c['posterior_margin_mm']
    a=P[T];allowed=np.all((a[:,:,0]>=lo[0]-margin)&(a[:,:,0]<=hi[0]+margin)&(a[:,:,2]>=zlo)&(a[:,:,2]<=zhi)&(a[:,:,1]<=yhi),axis=1)|(M>0)
    adj=[set() for _ in T]
    for v in E.values():
        if len(v)==2:adj[v[0]].add(v[1]);adj[v[1]].add(v[0])
    patch=set(seed)
    for _ in range(c['face_hops']):patch|={j for i in patch for j in adj[i] if allowed[j]}
    bd_edges=[e for e,v in E.items() if sum(int(i in patch) for i in v)==1 and (len(v)==2 or v[0] in patch)];oldbd=set(v for e in bd_edges for v in e);oldpatch=set(T[list(patch)].ravel())
    print('patch',len(patch),'skin',sum(M[i]==0 for i in patch),'verts',len(oldpatch),'boundary',len(oldbd),'bbox',P[list(oldpatch)].min(0),P[list(oldpatch)].max(0),flush=True)
    V=P.tolist();F=T.tolist();parents=list(range(f0));weights=[{i:1.}for i in range(n0)];midparents=[];split_orig=set()
    for _ in range(c['rounds']):
        EE=edges(np.asarray(F));Q=np.asarray(V);spl={}
        for e,fs in sorted(EE.items()):
            if len(fs)!=2 or not all(parents[i] in patch for i in fs):continue
            if (M[parents[fs[0]]]==2)!=(M[parents[fs[1]]]==2):continue
            a,b=e
            if np.linalg.norm(Q[a]-Q[b])<=c['edge_mm']:continue
            idx=len(V);V.append(((Q[a]+Q[b])*.5).tolist());ww=collections.defaultdict(float)
            for i in (a,b):
                for k,v in weights[i].items():ww[k]+=.5*v
            weights.append(dict(ww));midparents.append((idx,a,b));spl[e]=idx
        if not spl:break
        Q=np.asarray(V);nold=len(F)
        for i in range(nold):
            t=F[i];mm=[spl.get(tuple(sorted((t[j],t[(j+1)%3]))))for j in range(3)];count=sum(v is not None for v in mm)
            if not count:continue
            par=parents[i];split_orig.add(par)
            if count==1:
                k=next(j for j in range(3)if mm[j] is not None);a,b,d=[t[(k+j)%3]for j in range(3)];h=mm[k];sub=[[a,h,d],[h,b,d]]
            elif count==2:
                k=next(j for j in range(3)if mm[j] is None);a,b,d=[t[(k+j)%3]for j in range(3)];h,j=mm[(k+1)%3],mm[(k+2)%3];s1=[[h,d,j],[a,b,h],[a,h,j]];s2=[[h,d,j],[a,b,j],[b,h,j]];sub=max((s1,s2),key=lambda q:quality(Q,q))
            else:
                a,b,d=t;h,j,k=mm;sub=[[a,h,k],[h,b,j],[k,j,d],[h,j,k]]
            F[i]=sub[0]
            for f in sub[1:]:F.append(f);parents.append(par)
        print('refined',len(spl),len(V),len(F),flush=True)
    V=np.asarray(V);F=np.asarray(F);parents=np.asarray(parents);newmat=M[parents];patchfaces=np.isin(parents,list(patch));patchverts=np.unique(F[patchfaces].ravel());ee=edges(F);bd=set(i for e,fs in ee.items() if sum(int(patchfaces[j])for j in fs)==1 for i in e)
    assert bd==oldbd and np.array_equal(V[:n0],P)
    loc={int(v):i for i,v in enumerate(patchverts)};p=V[patchverts];f=np.array([[loc[int(v)]for v in t]for t in F[patchfaces]]);m=newmat[patchfaces];n=len(p)
    e=collections.defaultdict(float);mass=np.zeros(n);neigh=collections.defaultdict(dict)
    # True 3D cotangent metric gives physical surface curvature and avoids
    # near-zero frontal projected area at the intentional wet closure.
    for t in f:
        X=p[t];cross=np.linalg.norm(np.cross(X[1]-X[0],X[2]-X[0]));ar=max(float(cross)*.5,c['area_floor_mm2']);mass[t]+=ar/3.
        for j in range(3):
            i0,i1,i2=t[j],t[(j+1)%3],t[(j+2)%3];a,b=p[i1]-p[i0],p[i2]-p[i0];co=float(a@b)/max(float(np.linalg.norm(np.cross(a,b))),c['area_floor_mm2']*2)
            e[tuple(sorted((int(i1),int(i2))))]+=.5*np.clip(co,-c['cotan_cap'],c['cotan_cap']);l=float(np.linalg.norm(p[i1]-p[i2]));neigh[i1][i2]=l;neigh[i2][i1]=l
    Vlip=set(f[m==1].ravel());Vcrease=set(f[m==2].ravel());Vouter=set(f[m==0].ravel())&Vlip
    def dist(src):
        z=np.full(n,np.inf);h=[]
        for i in src:z[i]=0;heapq.heappush(h,(0.,i))
        while h:
            a,i=heapq.heappop(h)
            if a!=z[i]:continue
            for j,l in neigh[i].items():
                b=a+l
                if b<z[j]:z[j]=b;heapq.heappush(h,(b,j))
        return z
    collar={int(v)for e,fs in ee.items() if sum(int(patchfaces[j])for j in fs)==1 for j in fs if patchfaces[j] for v in F[j]};db=dist([loc[i]for i in collar]);center=(lo[0]+hi[0])*.5;middle=(lo[2]+hi[2])*.5;oldlip=[i for i in Vlip if patchverts[i]<n0];crest=set()
    for side in (-1,1):
        pool=[i for i in oldlip if abs(p[i,0]-center)<(hi[0]-lo[0])*.22 and side*(p[i,2]-middle)>0]
        if pool:
            best=min(p[i,1]for i in pool);crest|={i for i in pool if p[i,1]<best+c['crest_keep_mm']}
    ends={min(Vouter,key=lambda i:p[i,0]),max(Vouter,key=lambda i:p[i,0])}
    locked=set(np.where(db<=c['boundary_keep_mm'])[0])|Vcrease|ends|crest;active=np.array(sorted(set(range(n))-locked));skinmask=np.array([i not in Vlip and i not in Vcrease for i in range(n)])
    rr=[];cc=[];dd=[];dia=np.zeros(n)
    for (a,b),v in e.items():
        rr.extend((a,b));cc.extend((b,a));dd.extend((-v,-v));dia[a]+=v;dia[b]+=v
    rr.extend(range(n));cc.extend(range(n));dd.extend(dia);K=sparse.csr_matrix((dd,(rr,cc)),shape=(n,n));mass=np.maximum(mass,c['area_floor_mm2']);B=sparse.diags(1./np.sqrt(mass))@K
    roww=np.where(skinmask,1.,c['lip_curvature_weight']);roww[list(Vcrease)]=c['crease_curvature_weight'];B=sparse.diags(roww)@B
    ramp=np.clip((db-c['boundary_keep_mm'])/c['boundary_transition_mm'],0,1);ramp=ramp*ramp*(3-2*ramp);lam=np.where(skinmask,c['skin_lambda_mm'],c['lip_lambda_mm']);lam=np.maximum(c['min_lambda_mm'],lam*ramp)
    fidelity=np.sqrt(mass)/lam**2;A=B[:,active];reg=fidelity[active]**2;rhs=-(A.T@(B@p[:,1]));H=(A.T@A+sparse.diags(reg)).tocsr();d=spsolve(H.tocsc(),rhs);cap=np.where(skinmask[active],c['skin_cap_mm'],c['lip_cap_mm']);fixed=np.zeros(len(active),bool);sol=np.zeros(len(active))
    for _ in range(12):
        bad=(~fixed)&(np.abs(d)>cap+1e-8)
        if not bad.any():break
        sol[bad]=np.sign(d[bad])*cap[bad];fixed|=bad;free=np.where(~fixed)[0];fx=np.where(fixed)[0]
        if not len(free):break
        d[fx]=sol[fx];d[free]=spsolve(H[free][:,free].tocsc(),rhs[free]-H[free][:,fx]@sol[fx])
    assert np.max(np.abs(d)-cap)<1e-6
    delta=np.zeros(n);delta[active]=d;new=V.copy();new[patchverts,1]+=delta
    A0,N0=geometry(V,F);A1,N1=geometry(new,F);affected=np.any(np.isin(F,patchverts[active]),axis=1);ratio=A1[affected]/A0[affected];dot=np.sum(N0[affected]*N1[affected],axis=1);pairs=np.array([j for e,j in ee.items()if len(j)==2 and all(patchfaces[k]for k in j)]);ang=lambda N:np.degrees(np.arccos(np.clip(np.sum(N[pairs[:,0]]*N[pairs[:,1]],axis=1),-1,1)))
    aa,bb=ang(N0),ang(N1);chg=np.abs(delta)>1e-4;oldsurv=patchverts[(patchverts<n0)&chg];witness={}
    for i,j in c.get('diagnostic_witnesses', []):
        cand=[fs for e,fs in ee.items() if len(fs)==2 and {int(parents[k]) for k in fs}=={i,j}]
        if cand:witness[f'{i}-{j}']=[[float(np.degrees(np.arccos(np.clip(N0[a]@N0[b],-1,1)))),float(np.degrees(np.arccos(np.clip(N1[a]@N1[b],-1,1))))]for a,b in cand]
    metrics={'patch_angle_before_deg':np.percentile(aa,[50,90,95,99,100]).tolist(),'patch_angle_after_deg':np.percentile(bb,[50,90,95,99,100]).tolist(),'max_angle_growth_deg':float(max(bb-aa)),'min_area_ratio':float(min(ratio)),'max_area_ratio':float(max(ratio)),'min_normal_dot':float(min(dot)),'max_skin_delta_mm':float(np.max(np.abs(delta[skinmask]))),'max_lip_delta_mm':float(np.max(np.abs(delta[~skinmask]))),'rms_skin_delta_mm':float(np.sqrt(np.mean(delta[skinmask]**2))),'rms_lip_delta_mm':float(np.sqrt(np.mean(delta[~skinmask]**2)))}
    report={'original_patch_triangles':sorted(int(i) for i in patch),'old_patch_vertices':sorted(int(i) for i in oldpatch),'original_boundary_edges':[list(e) for e in bd_edges],'patch_boundary_vertex_ids':sorted(int(i) for i in bd),'locked_ids':sorted(int(patchverts[i])for i in locked),'tangent_collar_ids':sorted(collar),'crease_ids':sorted(int(patchverts[i])for i in Vcrease),'crest_ids':sorted(int(patchverts[i])for i in crest),'commissure_ids':sorted(int(patchverts[i])for i in ends),'changed_survivor_ids':oldsurv.tolist(),'affected_old_vertex_ids':sorted(int(i) for i in oldpatch),'split_original_triangles':sorted(int(i) for i in split_orig),'new_vertex_weights':{str(i):sorted(weights[i].items())for i in range(n0,len(V))},'old_to_new_triangles':{str(i):np.where(parents==i)[0].tolist()for i in sorted(split_orig)},'triangle_parent':parents.tolist(),'vertex_y_delta_m':((new[:,1]-V[:,1])/1000).tolist(),'new_triangles':F.tolist(),'new_mids':midparents,'witness_dihedral_deg':witness,'metrics':metrics}
    return V/1000.,new/1000.,F,parents,report
