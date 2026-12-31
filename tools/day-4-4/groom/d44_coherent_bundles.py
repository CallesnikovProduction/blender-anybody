"""Hierarchical flow-neighborhood strand grouping with preserved native roots/length.
No source photos, pigment changes, density inflation, scalp cards, or nearest roots.
One isolated active scene only. Generic model-space parameters in explicit config.
"""
from __future__ import annotations
import json,hashlib,sys
from pathlib import Path
import numpy as np
FACE='FaceFit and folded lid margins'
SUPPORT='Cranial vault and cervical support'
HAIR='Scalp • strand groom'
def smooth(x):
    x=np.clip(x,0.,1.);return x*x*(3.-2.*x)
def sha(a):
    return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def cfg_dict(c):
    return json.loads(Path(c).read_text())if isinstance(c,(str,Path))else dict(c)
def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-14)
def feature_space(P,cfg):
    # Actual native root-to-visible-shaft/flow neighborhoods, not regular angular sectors.
    K=P.shape[1];ids=np.rint(np.asarray(cfg['feature_fractions'])*(K-1)).astype(int);w=np.asarray(cfg['feature_weights'],float)
    assert len(ids)==len(w) and np.all(w>0)
    return (P[:,ids].astype(float)*w[None,:,None]).reshape(len(P),-1)
def cluster(P,cfg):
    F=feature_space(P,cfg);F=(F-F.mean(0))/max(np.ptp(P[:,0,0]),1e-6);k=int(cfg['groups']);seed=int(cfg['seed']);rng=np.random.default_rng(seed)
    # Deterministic seeded far-apart actual flow neighborhoods. Fewer groups than
    # hundreds of fibers each: a visible broad lock, not a repeating fine cable.
    C=[F[int(rng.integers(len(F)))]];dd=((F-C[0])**2).sum(1)
    for _ in range(1,k):
        # Weighted k-means++ avoids assigning isolated extreme ends a whole lock.
        idx=int(rng.choice(len(F),p=dd/dd.sum()));C.append(F[idx]);dd=np.minimum(dd,((F-F[idx])**2).sum(1))
    C=np.asarray(C);labels=np.zeros(len(F),int)
    for _ in range(int(cfg['lloyd_iterations'])):
        dist=((F[:,None,:]-C[None,:,:])**2).sum(2);new=dist.argmin(1)
        nc=np.array([F[new==j].mean(0)if np.any(new==j)else C[j]for j in range(k)])
        done=np.array_equal(labels,new);labels=new;C=nc
        if done:break
    # Promote substantial coherent groups only. Merge tiny terminal or root outliers
    # into the nearest real group in native trajectory feature space.
    count=np.bincount(labels,minlength=k);good=np.flatnonzero(count>=int(cfg['min_group_count']));assert len(good)>=max(4,int(k*.70))
    C=C[good];D=((F[:,None,:]-C[None,:,:])**2).sum(2);order=np.argsort(D,axis=1,kind='stable');labels=order[:,0];second=order[:,1]
    d0=D[np.arange(len(F)),labels];d1=D[np.arange(len(F)),second];confidence=np.clip((d1-d0)/np.maximum(d1,1e-12),0,1)
    return labels,second,confidence
def frame(guide,origin):
    T=normalize(np.gradient(guide,axis=0,edge_order=2))
    rad=guide-origin;rad[:,2]=np.maximum(rad[:,2],0.)
    u=np.cross(T,rad);bad=np.linalg.norm(u,axis=1)<1e-8
    for j in np.flatnonzero(bad):
        fallback=np.eye(3)[np.argmin(abs(T[j]))];u[j]=np.cross(T[j],fallback)
    u=normalize(u);v=normalize(np.cross(u,T))
    # Frame continuity; intrinsic width sign doesn't affect contraction.
    for j in range(1,len(u)):
        if u[j]@u[j-1]<0:u[j]*=-1;v[j]*=-1
    return T,u,v
def guide_geometry(P,I,cfg,origin):
    q=P[I].astype(float);cen=np.median(q,axis=0)
    # Medoid is a real trajectory, not synthetic target. Use robust central
    # tendency with a limited actual guide contribution to avoid identical rows.
    f=feature_space(q,cfg);med=int(np.argmin(np.sum((f-np.median(f,axis=0))**2,axis=1)))
    guide=(1-float(cfg['medoid_mix']))*cen+float(cfg['medoid_mix'])*q[med]
    T,u,v=frame(guide,origin);r=q-guide;du=np.sum(r*u[None,:,:],2);dv=np.sum(r*v[None,:,:],2)
    width=(np.quantile(du,.9,axis=0)-np.quantile(du,.1,axis=0))/2.
    depth=(np.quantile(dv,.9,axis=0)-np.quantile(dv,.1,axis=0))/2.
    return guide,T,u,v,width,depth
def limit_length(P,target,max_deg):
    # Preserve all original segment lengths; solve each next control from a
    # stable root/first three controls toward desired bundle cross-section,
    # constrained to a bounded directional deviation from its original segment.
    p=P.astype(float);res=p.copy();coslim=np.cos(np.deg2rad(max_deg));sinlim=np.sin(np.deg2rad(max_deg))
    for j in range(3,p.shape[1]):
        orig=p[:,j]-p[:,j-1];L=np.linalg.norm(orig,axis=1);a=normalize(orig);b=normalize(target[:,j]-res[:,j-1]);cs=np.sum(a*b,1);bad=cs<coslim
        if np.any(bad):
            v=normalize(b[bad]-a[bad]*cs[bad,None]);b[bad]=a[bad]*coslim+v*sinlim
        res[:,j]=res[:,j-1]+L[:,None]*b
    # Copy untouched root/first exits as original float32 exactly.
    res[:,:3]=p[:,:3]
    return res.astype('<f4')
def design(P,config,origin=None):
    cfg=cfg_dict(config);P=np.asarray(P,dtype='<f4');q=P.astype(float);K=P.shape[1];t=np.arange(K)/(K-1)
    if origin is None:
        # Model-only estimate from existing scalp root cloud. No invented hidden head dimensions.
        origin=np.array([np.median(q[:,0,0]),.5*(np.quantile(q[:,0,1],.10)+np.quantile(q[:,0,1],.90)),np.quantile(q[:,0,2],.40)])
    label,second,conf=cluster(q,cfg);groups=int(label.max()+1);W=float(np.ptp(q[:,0,0]));data=[]
    for g in range(groups):
        I=np.flatnonzero(label==g);G,T,u,v,width,depth=guide_geometry(q,I,cfg,origin)
        h=float(np.median(q[I,0,2]));front=float(smooth((origin[1]-G[K//2,1]+.05*W)/(.36*W)))
        width_mid=float(np.median(width[int(.25*K):int(.82*K)]))
        data.append({'i':g,'ids':I,'guide':G,'u':u,'v':v,'width':width,'depth':depth,'front':front,'h':h,'mid_width':width_mid})
    wref=float(np.median([x['mid_width']for x in data]));hrange=max(np.ptp([x['h']for x in data]),1e-6);hmin=min(x['h']for x in data)
    target=q.copy();amp=np.zeros(len(P));envs={};metrics=[]
    for d in data:
        g=d['i'];I=d['ids'];G,TU,TV=d['guide'],d['u'],d['v'];width,depth=d['width'],d['depth'];h=(d['h']-hmin)/hrange
        # Physical over/under layers gather and relax at different path lengths;
        # no uniform sinusoidal ribbing or repeated tip curl.
        onset=float(cfg['onset'])+float(cfg['onset_stagger'])*h
        release=float(cfg['release'])+float(cfg['release_stagger'])*(1-h)
        env=smooth((t-onset)/float(cfg['gather_ramp']))*(1-float(cfg['tip_release'])*smooth((t-release)/(max(1-release,.05))))
        env[:3]=0;envs[g]=env
        # Wider existing curtains receive more grouping; narrow outer locks
        # preserve their native separation, so the count is not a painted cap.
        broad=float(np.clip(d['mid_width']/max(wref,1e-6),.65,1.35));contraction=np.clip(float(cfg['contract'])*broad*(.90+.14*d['front']),.25,.57)
        # At Voronoi edges leave part of old cross-section to avoid grooves.
        strength=(.70+.30*smooth(conf[I]/.24))*contraction
        dif=q[I]-G[None,:,:];du=np.sum(dif*TU[None,:,:],2);dv=np.sum(dif*TV[None,:,:],2)
        # Gather only azimuth/transverse width; maintain root-normal thickness,
        # add a restrained convex core from actual neighboring populations.
        delta=-strength[:,None,None]*env[None,:,None]*du[:,:,None]*TU[None,:,:]
        roll=np.clip(float(cfg['radial_thicken'])*strength[:,None]*env[None,:]*dv,-float(cfg['max_roll_width'])*W,float(cfg['max_roll_width'])*W)
        core=float(cfg['core_lift'])*env[None,:]*np.minimum(width[None,:],.08*W)*np.exp(-.5*(du/np.maximum(width[None,:],.003*W))**2)
        # Radial cross-section sign may reverse at frame continuity; ensure
        # convex lift is outward from actual head center, never toward skin.
        radial=G-origin;radial[:,2]=np.maximum(radial[:,2],0);sign=np.where(np.sum(TV*radial,1)>=0.,1.,-1.)
        delta+=(roll+core*sign[None,:])[:,:,None]*TV[None,:,:]
        # Tight bound on any control proposal avoids extreme silhouette/volume.
        dlen=np.linalg.norm(delta,axis=2);delta*=np.minimum(1.,float(cfg['max_control_shift_width'])*W/np.maximum(dlen,1e-12))[:,:,None]
        target[I]=q[I]+delta;amp[I]=strength;metrics.append({'group':g,'count':len(I),'front':d['front'],'median_root_z_model_mm':d['h']*1000,'contraction':float(contraction),'onset':onset,'release':release,'width_model_mm':(width*1000).tolist(),'depth_model_mm':(depth*1000).tolist()})
    cand=limit_length(P,target,float(cfg['max_turn_deg']));return cand,target,label,data,metrics,origin

def diagnosis(P,Q,label,data,metrics,cfg):
    values=[];ind=[int(round((P.shape[1]-1)*k))for k in (.21,.34,.49,.65,.78,.90)]
    for d,rec in zip(data,metrics):
        I=d['ids'];u=d['u'];v=d['v'];G=d['guide'];a=P[I].astype(float)-G[None,:,:];b=Q[I].astype(float)-G[None,:,:]
        du=np.sum(a*u[None,:,:],2);dv=np.sum(a*v[None,:,:],2);qu=np.sum(b*u[None,:,:],2);qv=np.sum(b*v[None,:,:],2)
        def spread(x):return np.quantile(x,.9,axis=0)-np.quantile(x,.1,axis=0)
        ar,br=spread(du),spread(qu);av,bv=spread(dv),spread(qv);rat=br/np.maximum(ar,1e-10);dr=bv/np.maximum(av,1e-10)
        values.append((rat[ind],dr[ind],len(I)))
        rec.update({'width_ratio_new_old_selected':rat[ind].tolist(),'depth_ratio_new_old_selected':dr[ind].tolist(),'median_tip_xyz_old_new_mm':[(np.median(P[I,-1],0)*1000).tolist(),(np.median(Q[I,-1],0)*1000).tolist()]})
    w=np.array([x[2]for x in values]);r=np.array([x[0]for x in values]);d=np.array([x[1]for x in values]);med=np.median(r,axis=0);dm=np.median(d,axis=0)
    arc=lambda a:np.linalg.norm(np.diff(a.astype(float),axis=1),axis=2).sum(1)
    move=np.linalg.norm(Q-P,axis=2)*1000
    return {'group_count':len(values),'selected_control_indices':ind,'group_width_ratio_median':med.tolist(),'group_depth_ratio_median':dm.tolist(),'group_size_min_max':[int(w.min()),int(w.max())],'max_arc_length_error_model_mm':float(np.max(abs(arc(P)-arc(Q)))*1000),'point_shift_model_mm_quantiles':np.quantile(move,[.25,.5,.75,.95,1.]).tolist(),'endpoint_shift_model_mm_quantiles':np.quantile(move[:,-1],[.25,.5,.75,.95,1.]).tolist(),'per_group':metrics}

def _imports():
    for parent in Path(__file__).resolve().parents:
        for q in (parent/'tools',parent/'repo'/'tools'):
            if (q/'day-3-4/groom/d34_layered_hair.py').is_file():
                for z in ('day-3-3/groom','day-3-4/groom','day-3-9/groom','day-3-2/groom'):sys.path.insert(0,str(q/z))
                return
def apply_bundle_groom(scene,prefix,config):
    """Generic isolated native one- OR two-carrier callable, no new roots/style attrs/material."""
    _imports()
    import bpy
    from d34_layered_hair import Carrier,ROLES,choose,contacts,stats
    from d39_brow_infill import _read
    cfg=cfg_dict(config);choose(scene);get=lambda n:scene.objects[prefix+' | '+n];obj=get(HAIR);d=obj.data
    assert obj.type=='CURVES' and len(obj.users_scene)==1 and d.users==1 and not obj.modifiers and obj.parent is None and not obj.animation_data and d.surface is None
    P,R,N,A=_read(obj);roles=tuple(r for r in ROLES if r!=SUPPORT or prefix+' | '+SUPPORT in scene.objects)
    skin=Carrier([get(r)for r in roles if r in ROLES[:5]]);eyes=Carrier([get(r)for r in ROLES[5:]]);surface=Carrier([get(r)for r in roles])
    before={k:sha(v)for k,v in A.items()};yielded,target,label,data,metrics,origin=design(P,cfg);Q=P.copy();factor=[];roots=[];lost=[];failed=[];first_eye=[]
    for i,(p,r)in enumerate(zip(P,R)):
        if i%4000==0:print('D44_BUNDLE_NATIVE_CLEARANCE',i,len(P),flush=True)
        sg,*_=skin.sign(p[0]);roots.append(sg*1000)
        if not skin.hit(p[0],p[1]):lost.append(i)
        if eyes.hit(p[0],p[1])or not eyes.capsule(p[0],p[1],float(max(r[:2]))):first_eye.append(i)
        for k in (1.,.85,.70,.55,.40,.20,0.):
            cand=yielded[i] if k==1 else (p if k==0 else limit_length(p[None],p[None].astype(float)+k*(target[i:i+1]-p[None]),float(cfg['max_turn_deg']))[0])
            a,m=contacts(cand,r,surface)
            if not(a or m):Q[i]=cand;factor.append(k);break
        else:failed.append([i,a,m]);factor.append(-1.)
    f=np.asarray(factor);z=np.asarray(roots);bad=np.flatnonzero((z>.10)|(z<-1.));assert np.array_equal(P[:,:3],Q[:,:3])
    rec=diagnosis(P,Q,label,data,metrics,cfg);ratio=np.asarray(rec['group_width_ratio_median']);depth=np.asarray(rec['group_depth_ratio_median'])
    # Explicit falsifiable grouping pre-gate: actual middle-path width contraction
    # with volumetric depth and same length, no arbitrary technical threshold relaxation.
    group_ok=float(np.median(ratio[1:5]))<=1-float(cfg['min_width_contraction']) and np.min(depth[1:5])>.80
    physical=not(failed or lost or len(bad)or first_eye)
    accepted=float(np.mean(f>=.70))>=float(cfg['min_full_or_near_strength'])
    decision='PASS' if physical and accepted and group_ok and rec['max_arc_length_error_model_mm']<.001 and rec['point_shift_model_mm_quantiles'][-1]<=float(cfg['max_point_shift_mm'])else'HOLD'
    rec.update({'decision':decision,'groom_count':len(P),'changed_curves':int(np.any(P!=Q,axis=(1,2)).sum()),'first3_exact':True,'old_position_sha256':sha(P),'position_sha256':sha(Q),'radius_sha256':sha(R),'native_count_array_sha256':sha(N),'all_nonposition_attrs_exact':True,'source_material_names':[x.name if x else None for x in d.materials],'carrier_mesh_hashes':surface.marks,'actual_root_signed_mm':stats(z),'bad_root':len(bad),'lost_first_exit':len(lost),'eye_contact_first_segment':len(first_eye),'axis_or_radius_failed_strands':len(failed),'examples':failed[:10],'strength_counts':{str(x):int((f==x).sum())for x in np.unique(f)},'physical_pass':physical,'grouping_diagnostic_pass':bool(group_ok),'native_axis_radius_certificate':'Complete actual piecewise-native segment axes and adaptive Lipschitz max-radius capsules for all distal controls, first segment intentionally seated in skin; ocular root segment guarded. Not continuous evaluated spline/hair-hair or dynamic solver.'})
    print('D44_BUNDLE_RESULT',json.dumps({k:v for k,v in rec.items()if k!='per_group'}),flush=True)
    if decision!='PASS':return rec
    d.attributes['position'].data.foreach_set('vector',Q.reshape(-1,3).ravel());d.update_tag();P1,R1,N1,A1=_read(obj)
    assert np.array_equal(P1,Q)and np.array_equal(R1,R)and np.array_equal(N1,N)and set(A)==set(A1)and all(np.array_equal(A[k],A1[k])for k in A if k!='position')
    return rec
