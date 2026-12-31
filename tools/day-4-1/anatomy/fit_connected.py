"""Robust shared multi-view native deformation, no image/texture fitting.

Runtime inputs are a native mesh contract, a model-space control basis config and
frozen camera-family contour observations. The method does not choose or refit
cameras, inspect images, identify a person, or infer human dimensions. All fit
payloads and numerical results are private. The output is an additive shape
field; native Blender, contact, grooming and visual acceptance are separate.
"""
from __future__ import annotations
import argparse, json, math, hashlib, itertools
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu
from scipy.optimize import lsq_linear

def smooth(x):
    x=np.clip(x,0.,1.)
    return x*x*x*(10+x*(-15+6*x))

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def geometry(P,T):
    q=P[T];n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);a=np.linalg.norm(n,axis=1)
    return a,n/np.maximum(a[:,None],1.e-30)

def mesh_graph(P,T):
    e=np.sort(np.concatenate((T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]),axis=0),axis=1)
    e=np.unique(e[e[:,0]!=e[:,1]],axis=0)
    length=np.linalg.norm(P[e[:,0]]-P[e[:,1]],axis=1)
    assert np.all(length>1.e-7)
    return e,length

def build_basis(a,c):
    """One shared continuous graph in model coordinates; optional lower seam
    control duplicates displacement, never geometry connectivity."""
    P=a['P'];F=a['T'];SP=a['Cranial vault and cervical support_v'];ST=a['Cranial vault and cervical support_t'];seam=a['seam_pairs'].astype(int)
    nf,ns=len(P),len(SP);PM=np.vstack((P,SP))*1000.;x0=float(P[c['center_vertex'],0])*1000.
    f2n=np.arange(nf);s2n=np.arange(ns)+nf
    for i,j in seam:s2n[j]=i
    used=np.unique(np.r_[f2n,s2n]);remap=np.full(nf+ns,-1,int);remap[used]=np.arange(len(used))
    f2n=remap[f2n];s2n=remap[s2n];V=PM[used];Fnode=f2n[F];Snode=s2n[ST];Tnode=np.vstack((Fnode,Snode))
    # Preserve the original asymmetric mesh. Paired relative modes share one
    # coefficient (no mirrored vertices or fabricated personal asymmetry).
    x,y,z=V.T;ax=np.abs(x-x0);D0=np.zeros(len(V),bool)
    locks=np.unique(np.r_[a['e24'],a['hostverts'],a['contactverts'],a['lip']])
    D0[f2n[locks]]=True
    seam_f=set(seam[:,0]);all_boundary=set(a['boundary'].tolist())
    D0[f2n[sorted(all_boundary-seam_f)]]=True
    face_free=c['face_domain'];outside=(V[f2n,2]<face_free['z_min'])|(V[f2n,2]>face_free['z_max'])|(V[f2n,1]>face_free['y_max'])
    D0[f2n[outside]]=True
    # Calibration nasal core, not fitted using its own camera anchors.
    n=c['nose_lock'];u=PM[:nf];nasal=(np.abs(u[:,0]-x0)<n['x_abs_max'])&(u[:,2]>n['z_min'])&(u[:,2]<n['z_max'])&(u[:,1]<n['y_max'])
    D0[f2n[nasal]]=True
    D0[f2n[np.asarray(c.get('extra_face_locks',[]),dtype=int)]]=True
    D0[s2n[np.asarray(c.get('extra_support_locks',[]),dtype=int)]]=True
    allow=bool(c['allow_lower_seam']);support_domain=c['support_domain']
    D0[s2n[a['support_lock']]]=True
    if not allow:
        D0[s2n]=True
    else:
        p=PM[nf:];outside=(p[:,2]<support_domain['z_min'])|(p[:,2]>support_domain['z_max'])|(p[:,1]>support_domain['y_max'])
        D0[s2n[outside]]=True
        # Only anatomically adjacent lower seam may move; upper ear/temple/vault
        # seam remains exact. A broad support graph smoothly extends the field.
        for i,j in seam:
            if PM[i,2]>support_domain['z_max']:D0[f2n[i]]=True
    edges,length=mesh_graph(V,Tnode)
    G=sparse.coo_matrix((np.r_[length,length],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(V),len(V))).tocsr()
    dist=dijkstra(G,indices=np.flatnonzero(D0),min_only=True)
    fade=smooth(dist/c['lock_fade_mm'])
    ew=1./np.maximum(length,c['min_edge_mm'])**2
    W=sparse.coo_matrix((np.r_[ew,ew],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(V),len(V))).tocsr()
    L=sparse.diags(np.asarray(W.sum(axis=1)).ravel())-W
    free=np.flatnonzero(~D0);assert len(free)>0
    A=(sparse.eye(len(V),format='csr')+c['screen_lambda']*L)[free][:,free].tocsc();solve=splu(A).solve
    support_only=np.ones(len(V),bool);support_only[f2n]=False
    # Support is not separately sculpted from an unseen contour. Only a local
    # extension adjacent to the paired seam is admitted, with strong attenuation.
    seam_nodes=f2n[seam[:,0]];seam_dist=dijkstra(G,indices=seam_nodes,min_only=True)
    sweight=np.ones(len(V));sweight[support_only]=c['support_target_fraction']*smooth((support_domain['fade_mm']-seam_dist[support_only])/support_domain['fade_mm'])
    modes=[];names=[];bounds=[]
    for m in c['modes']:
        cx,cy,cz=map(float,m['center_mm']);rx,ry,rz=map(float,m['sigma_mm'])
        target=np.exp(-.5*((ax-cx)/rx)**2-.5*((y-cy)/ry)**2-.5*((z-cz)/rz)**2)*fade*sweight
        # Smooth compact support vertically and anterior/posterior; do not
        # extrapolate effects into the unseen rear vault.
        target*=smooth((face_free['z_max']-z)/c['domain_fade_mm'])*smooth((z-face_free['z_min'])/c['domain_fade_mm'])*smooth((face_free['y_max']-y)/c['domain_fade_mm'])
        # Unit direction by anatomical coordinate, not screen image.
        dr=np.zeros_like(V)
        if m['axis']=='width':dr[:,0]=np.sign(x-x0)*smooth(ax/c['midline_fade_mm'])
        elif m['axis']=='depth':dr[:,1]=-1.
        elif m['axis']=='height':dr[:,2]=1.
        else:raise ValueError(m['axis'])
        q=np.zeros_like(V)
        for k in range(3):q[free,k]=solve((target[:,None]*dr)[free,k])
        q*=fade[:,None]
        q[D0]=0.
        # Per coefficient unit is one model-mm at the strongest free point.
        # Keep support extension physically subordinate to face.
        mx=np.max(np.linalg.norm(q[f2n],axis=1))
        if mx<1e-8:raise ValueError('empty mode '+m['name'])
        q/=mx
        modes.append(q*.001);names.append(m['name']);bounds.append(float(m['max_abs_mm']))
    B=np.stack(modes,axis=-1)
    assert not np.any(B[D0]),'protected graph nodes moved'
    assert np.array_equal(B[f2n[seam[:,0]]],B[s2n[seam[:,1]]]),'seam field not common'
    BF,BS=B[f2n],B[s2n]
    # Graph regularization penalizes abrupt relative movement and unsupported
    # support displacement instead of a narrow hard-curvature island.
    E=(B[edges[:,0]]-B[edges[:,1]])*1000./length[:,None,None]
    grad=np.reshape(E,(-1,len(names)));support=np.reshape(B[support_only]*1000.,(-1,len(names)))
    reg=np.eye(len(names))/(c['coefficient_prior_mm']**2)
    reg+=c['gradient_penalty']*(grad.T@grad)/max(len(edges),1)
    if len(support):reg+=c['support_penalty']*(support.T@support)/max(len(support)//3,1)
    return BF,BS,names,np.asarray(bounds),reg,dict(face_locked=np.flatnonzero(D0[f2n]).tolist(),support_locked=np.flatnonzero(D0[s2n]).tolist(),seam_pairs=seam.tolist(),mode_max_support_mm=[float(np.max(np.linalg.norm(BS[:,:,i],axis=1))*1000.)for i in range(len(names))])

def project(P,cam):
    R=np.asarray(cam['R'],float);t=np.asarray(cam['t'],float)
    Q=P@R.T+t;z=Q[:,2]
    if np.any(z<=1.e-6):raise ValueError('camera behind or crossing model')
    f=np.asarray(cam['f'],float).ravel();f=np.repeat(f,2)if len(f)==1 else f
    c=np.asarray(cam['c'],float);uv=Q[:,:2]/z[:,None]*f+c
    if cam.get('mirror',False):uv[:,0]=cam['image_size'][0]-1-uv[:,0]
    return uv,z

def project_jac(P,cam):
    R=np.asarray(cam['R'],float);t=np.asarray(cam['t'],float)
    q=P@R.T+t;z=q[:,2];f=np.asarray(cam['f'],float).ravel();f=np.repeat(f,2)if len(f)==1 else f
    J=np.empty((len(P),2,3))
    for k in range(2):J[:,k,:]=f[k]*(R[k][None,:]*z[:,None]-q[:,k,None]*R[2][None,:])/z[:,None]**2
    if cam.get('mirror',False):J[:,0]*=-1
    return J

def contours(P,E,cam,ys,sides):
    """Project piecewise-linear native triangle edges; row extrema produce
    actual silhouette of their projected union. Perspective-correct edge
    interpolation yields a stable native 3D parent and local derivative.
    """
    uv,z=project(P,cam);a=uv[E[:,0]];b=uv[E[:,1]];den=b[:,1]-a[:,1];lo=np.minimum(a[:,1],b[:,1]);hi=np.maximum(a[:,1],b[:,1]);out=[]
    for yy,side in zip(ys,sides):
        ii=np.flatnonzero((yy>=lo-1.e-9)&(yy<=hi+1.e-9)&(np.abs(den)>1.e-9))
        if len(ii)==0:out.append(None);continue
        t=np.clip((yy-a[ii,1])/den[ii],0.,1.);xx=a[ii,0]+t*(b[ii,0]-a[ii,0]);j=int(np.argmin(xx)if side=='left'else np.argmax(xx));k=int(ii[j]);u=float(t[j]);v0,v1=E[k]
        ww=np.array([(1-u)/z[v0],u/z[v1]]);ww/=ww.sum()
        slope=float((b[k,0]-a[k,0])/den[k])
        out.append((float(xx[j]),(int(v0),int(v1)),ww,slope))
    return out

def robust_rho(x,delta):
    ab=np.abs(x);return np.where(ab<=delta,.5*x*x,delta*(ab-.5*delta))

def parse_views(doc):
    """Normalized schema: {views:[{id,group,image_size,cases:[{R,t,f,c,
    mirror,...}],observations:[{xy,sigma_px,side,feature,weight,fit}]}]}.
    Camera groups represent correlated frames/camera families, not independent
    samples. No path to images is required by the solver."""
    if not isinstance(doc,dict) or 'views'not in doc:raise ValueError('normalize authorized camera-family input first')
    out=[]
    for view in doc['views']:
        cases=[]
        for ca in view['cases']:
            q=dict(ca);q['image_size']=view['image_size'];cases.append(q)
        obs=[]
        for j,row in enumerate(view['observations']):
            if row.get('side')not in ('left','right'):continue
            if row.get('visible_skin',True) is False:continue
            xy=np.asarray(row['xy'],float);assert xy.shape==(2,) and np.all(np.isfinite(xy))
            obs.append(dict(row,xy=xy,sigma_px=float(row['sigma_px']),oid=str(view['id'])+':'+str(j)))
        if cases and obs:out.append(dict(id=str(view['id']),group=str(view.get('group',view['id'])),cases=cases,observations=obs))
    if not out:raise ValueError('no admissible contour observations')
    return out

def rows_for(P,E,B,views,coeff,settings):
    Q=P+np.einsum('vdk,k->vd',B,coeff);rows=[]
    for view in views:
        obs=view['observations'];yy=np.array([x['xy'][1]for x in obs]);sides=[x['side']for x in obs]
        for k,cam in enumerate(view['cases']):
            cs=contours(Q,E,cam,yy,sides)
            for o,q in zip(obs,cs):
                if q is None:continue
                pred,ids,w,slope=q
                # x-at-fixed-y derivative = dx - silhouette slope*dy.
                # At nearly horizontal edge, use limited normal correspondence
                # and downweight its unstable row rather than exploding slope.
                sl=float(np.clip(slope,-settings['slope_cap'],settings['slope_cap']))
                point=np.einsum('i,ij->j',w,Q[list(ids)])[None,:]
                Jp=project_jac(point,cam)[0]
                Bp=np.einsum('i,ijk->jk',w,B[list(ids)])
                dJ=(Jp[0]-sl*Jp[1])@Bp
                r=float(o['xy'][0]-pred)
                sigma=max(1.,float(o['sigma_px']),settings['fit_rms_factor']*float(cam.get('fit_rms',0.)))
                weight=float(o.get('weight',1.)) / (1.+abs(slope-sl))
                rows.append(dict(oid=o['oid'],group=view['group'],view=view['id'],case=k,feature=o.get('feature','contour'),fit=bool(o.get('fit',True)),r=r,sigma=sigma,jac=dJ,w=weight,parent=ids,pred=pred,target=float(o['xy'][0]),y=float(o['xy'][1]),side=o['side']))
    return rows

def select_data(rows,c):
    by={}
    for r in rows:by.setdefault(r['oid'],[]).append(r)
    eligible=set();info={}
    for oid,rr in by.items():
        x=np.asarray([r['r']for r in rr]);sg=float(np.sign(np.median(x)));frac=0. if sg==0 else float(np.mean(np.sign(x)==sg));med=float(np.median(x));sigma=float(np.median([r['sigma']for r in rr]))
        ok=bool(rr[0]['fit']and frac>=c['consistency_min'] and abs(med)>=sigma*c['residual_sigma_min'])
        if ok:eligible.add(oid)
        info[oid]=dict(view=rr[0]['view'],group=rr[0]['group'],feature=rr[0]['feature'],median_px=med,sign_fraction=frac,sigma_px=sigma,eligible=ok,cases=len(rr))
    return eligible,info

def fit_weights(rows,eligible):
    rr=[r for r in rows if r['oid']in eligible]
    counts={};groups={}
    for r in rr:counts[r['oid']]=counts.get(r['oid'],0)+1;groups.setdefault(r['group'],set()).add(r['oid'])
    # Each sequence burst equal weight; neighboring frames and alternate focal
    # hypotheses are not counted as independent observations.
    return rr,np.asarray([r['w']/(counts[r['oid']]*len(groups[r['group']]))for r in rr],float)

def metrics(rows):
    out={}
    for r in rows:out.setdefault(r['group'],[]).append(r)
    aa={}
    for g,rr in out.items():
        p=np.asarray([r['r']for r in rr]);q=np.asarray([r['r']/r['sigma']for r in rr])
        aa[g]=dict(rows=len(rr),median_signed_px=float(np.median(p)),median_abs_px=float(np.median(abs(p))),rms_norm=float(np.sqrt(np.mean(q*q))),median_abs_norm=float(np.median(abs(q))))
    return aa

def fast_guard(P,F,SP,ST,BF,BS,coeff,c):
    D=np.einsum('vdk,k->vd',BF,coeff);DS=np.einsum('vdk,k->vd',BS,coeff)
    maxd=float(np.max(np.linalg.norm(D,axis=1))*1000.);maxs=float(np.max(np.linalg.norm(DS,axis=1))*1000.)
    if maxd>c['max_face_delta_mm'] or maxs>c['max_support_delta_mm']:return False,{'max_face_delta_mm':maxd,'max_support_delta_mm':maxs}
    vals={}
    for name,V,T,DD in (('face',P,F,D),('support',SP,ST,DS)):
        a,n=geometry(V,T);b,m=geometry(V+DD,T);aR=b/a;dot=np.einsum('ij,ij->i',n,m)
        vals[name]=dict(area_min=float(aR.min()),area_max=float(aR.max()),normal_dot_min=float(dot.min()))
        if aR.min()<c['area_min']or aR.max()>c['area_max']or dot.min()<c['normal_dot_min']:return False,vals
    vals.update(max_face_delta_mm=maxd,max_support_delta_mm=maxs)
    return True,vals

def solve(P,F,SP,ST,BF,BS,views,names,bounds,reg,c):
    edges,_=mesh_graph(P,F);zero=np.zeros(len(names));baseline=rows_for(P,edges,BF,views,zero,c);eligible,sign_report=select_data(baseline,c)
    if not eligible:raise RuntimeError('No repeat-compatible contour constraints exceed uncertainty')
    if len({r['group']for r in baseline if r['oid']in eligible})<c['min_groups']:raise RuntimeError('Insufficient repeated view groups')
    eig,U=np.linalg.eigh(reg);L=np.diag(np.sqrt(np.maximum(eig,1.e-12)))@U.T
    def obj(rr,x):
        rows,w=fit_weights(rr,eligible);r=np.array([u['r']/u['sigma']for u in rows])
        return float(np.sum(w*robust_rho(r,c['huber_delta']))+.5*x@reg@x)
    current=zero;rows=baseline;history=[dict(iteration=0,objective=obj(rows,current),coeff=current.tolist())]
    for it in range(c['iterations']):
        rr,w=fit_weights(rows,eligible)
        sig=np.asarray([r['sigma']for r in rr]);r=np.asarray([x['r']for x in rr]);J=np.asarray([x['jac']for x in rr]);nres=r/sig
        # Reweighted, bounded absolute coefficient solve around current shape.
        irls=np.minimum(1.,c['huber_delta']/np.maximum(np.abs(nres),1.e-12));scale=np.sqrt(w*irls)/sig
        A=np.vstack((J*scale[:,None],L));y=np.r_[(r+J@current)*scale,np.zeros(len(names))]
        ans=lsq_linear(A,y,bounds=(-bounds,bounds),tol=1.e-10,lsmr_tol='auto').x
        accepted=False
        for alpha in (1.,.5,.25,.125):
            trial=current+alpha*(ans-current)
            ok,guard=fast_guard(P,F,SP,ST,BF,BS,trial,c)
            if not ok:continue
            tr=rows_for(P,edges,BF,views,trial,c);value=obj(tr,trial)
            if value<obj(rows,current)-1.e-7:
                current=trial;rows=tr;accepted=True;history.append(dict(iteration=it+1,step=alpha,objective=value,coeff=current.tolist(),geometry_guard=guard));break
        if not accepted:break
    rr,w=fit_weights(rows,eligible);J=np.asarray([r['jac']/r['sigma']for r in rr]);sv=np.linalg.svd(J*np.sqrt(w)[:,None],compute_uv=False)
    ok,guard=fast_guard(P,F,SP,ST,BF,BS,current,c);assert ok
    return current,dict(baseline=metrics(baseline),candidate=metrics(rows),sign_report=sign_report,eligible_observations=len(eligible),eligible_groups=sorted({r['group']for r in baseline if r['oid']in eligible}),history=history,coefficients={n:float(v)for n,v in zip(names,current)},projected_singular_values=sv.tolist(),geometry_guard=guard,baseline_rows=[{k:v for k,v in r.items()if k!='jac'}for r in baseline],candidate_rows=[{k:v for k,v in r.items()if k!='jac'}for r in rows])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--native',type=Path,required=True);ap.add_argument('--cameras',type=Path,required=True);ap.add_argument('--config',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    data=np.load(a.native);cfg=json.loads(a.config.read_text());views=parse_views(json.loads(a.cameras.read_text()));BF,BS,names,bounds,reg,basis=build_basis(data,cfg['basis']);P,T=data['P'],data['T'];SP,ST=data['Cranial vault and cervical support_v'],data['Cranial vault and cervical support_t']
    coeff,report=solve(P,T,SP,ST,BF,BS,views,names,bounds,reg,cfg['fit'])
    D=np.einsum('vdk,k->vd',BF,coeff);DS=np.einsum('vdk,k->vd',BS,coeff)
    assert np.array_equal(D[data['seam_pairs'][:,0]],DS[data['seam_pairs'][:,1]])
    a.out.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.out/'fit-field.npz',face_delta=D,support_delta=DS,face_basis=BF,support_basis=BS,coefficients=coeff,names=np.asarray(names))
    report.update(basis=basis,source_native_sha256=digest(a.native),camera_file_sha256=digest(a.cameras),config_sha256=digest(a.config),max_face_delta_mm=float(np.max(np.linalg.norm(D,axis=1))*1000),max_support_delta_mm=float(np.max(np.linalg.norm(DS,axis=1))*1000),affected_face_vertices=np.flatnonzero(np.linalg.norm(D,axis=1)>1.e-12).tolist(),affected_support_vertices=np.flatnonzero(np.linalg.norm(DS,axis=1)>1.e-12).tolist())
    (a.out/'fit-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print('D41_CONNECTED_FIT',report['coefficients'],report['geometry_guard'],report['eligible_groups'],flush=True)
if __name__=='__main__':main()
