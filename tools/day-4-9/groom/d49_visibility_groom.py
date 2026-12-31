"""One visibility-first static exposed forelock prototype. Actual frontmost
native capsule IDs seed one connected rooted guide family; never gather
unrelated hair. Preflight visible projected edge shift, physical, and complete
strict rear/eye gates before any native save. No pigment modification."""
import json,sys,numpy as np
from pathlib import Path
from mathutils import Vector
from d49_flow_hair import native,native_marks,cfg,choose,contacts,smooth,sha,stats,limit_length,raster,compare
from d32_aperture_groom_probe import frame,coverage,mesh
from d45_hierarchical_groom import projection
from d48_facial_flow import opacity_context
from d34_layered_hair import FACE

def frontmost(P,R,B,grid,depth,hit):
    """Actual exact max-endpoint projected capsule footprint, per cell foremost
    visible native fibre ID. Collision and silhouette remain separate."""
    lo=np.asarray(grid['origin_xy']);step=float(grid['step']);nx,ny=grid['nx'],grid['ny'];K=P.shape[1]-1
    dd=depth.ravel();hh=hit.ravel();top=np.full(nx*ny,-np.inf);winner=np.full(nx*ny,-1,np.int32)
    for st in range(0,len(P),180):
        xx=P[st:st+180].astype(float)@B;a=xx[:,:-1].reshape(-1,3);v=(xx[:,1:]-xx[:,:-1]).reshape(-1,3);rad=np.maximum(R[st:st+180,:-1],R[st:st+180,1:]).ravel()/step;a[:,:2]=(a[:,:2]-lo)/step;v[:,:2]/=step
        z=a[:,:2]+v[:,:2];mi=np.maximum(np.ceil(np.minimum(a[:,:2],z)-rad[:,None]).astype(int),0);ma=np.minimum(np.floor(np.maximum(a[:,:2],z)+rad[:,None]).astype(int),np.array([nx-1,ny-1]));sz=np.maximum(ma-mi+1,0);count=sz[:,0]*sz[:,1];ix=np.repeat(np.arange(len(count)),count)
        if not len(ix):continue
        off=np.arange(len(ix))-np.repeat(np.cumsum(count)-count,count);xy=np.column_stack((mi[ix,0]+off%sz[ix,0],mi[ix,1]+off//sz[ix,0]));pix=xy[:,1]*nx+xy[:,0];vv=v[ix,:2];frac=np.clip(np.sum((xy-a[ix,:2])*vv,axis=1)/np.maximum(np.sum(vv*vv,1),1e-18),0,1);near=a[ix,:2]+vv*frac[:,None];dist2=np.sum((xy-near)**2,1);ok=dist2<=rad[ix]**2;dep=a[ix,2]+frac*v[ix,2]+step*np.sqrt(np.maximum(rad[ix]**2-dist2,0));good=ok&((~hh[pix])|(dep>dd[pix]+1e-8));ids=pix[good];d=dep[good];f=(st+ix[good]//K).astype(np.int32)
        if not len(ids):continue
        uniq=np.unique(ids);old=top[uniq].copy();np.maximum.at(top,ids,d);winner[uniq[top[uniq]>old]]=-1;win=(d==top[ids]);np.maximum.at(winner,ids[win],f[win])
    return winner.reshape(ny,nx),top.reshape(ny,nx)

def component(parents,score,T):
    edges={int(k):set(T[k].tolist())for k in parents};remain=set(edges);parts=[]
    while remain:
        i=remain.pop();todo=[i];group=[i]
        while todo:
            k=todo.pop();j=[j for j in remain if len(edges[k]&edges[j])>=2]
            for a in j:remain.remove(a);todo.append(a);group.append(a)
        parts.append(group)
    return max(parts,key=lambda K:sum(score.get(k,0)for k in K))if parts else []
def edge_shift(old,new,hit,grid,B,selected,origin,side,zrange,c):
    """Leading edge of all actual visible hair on skin, not merely selected
    shaft motion. Stable bands with actual selected guide first hits."""
    lo=np.asarray(grid['origin_xy']);s=float(grid['step']);X=lo[0]+s*np.arange(grid['nx']);Z=lo[1]+s*np.arange(grid['ny']);h=int(c['edge_band_cells']);center=float(origin@B[:,0]);rad=side*(X-center);sidemask=rad>=0
    rows=[]
    for a in range(0,len(Z),h):
        b=min(len(Z),a+h);z=float(np.mean(Z[a:b]))
        if not zrange[0]<=z<=zrange[1]:continue
        M0=(old[a:b]>=0)&hit[a:b]&sidemask[None,:];M1=(new[a:b]>=0)&hit[a:b]&sidemask[None,:]
        if M0.sum()<c['min_edge_band_hits']or M1.sum()<c['min_edge_band_hits']:continue
        y,j=np.where(M0);x,k=np.where(M1);oedge=float(np.quantile(rad[j],c['edge_quantile']));nedge=float(np.quantile(rad[k],c['edge_quantile']));near0=M0&(rad[None,:]<=oedge+c['edge_family_band_mm']*.001);near1=M1&(rad[None,:]<=nedge+c['edge_family_band_mm']*.001)
        f0=old[a:b][near0];f1=new[a:b][near1];n0=int(selected[f0].sum());n1=int(selected[f1].sum())
        # Sign of inward actual leading envelope movement; require contiguous
        # representative bands and real exposed chosen family after the move.
        delta=(oedge-nedge)*1000;good=delta>=c['min_connected_edge_shift_mm']and n1>=c['min_family_edge_hits']
        rows.append({'block':a//h,'z_mm':z*1000,'old_new_edge_mm':[oedge*1000,nedge*1000],'inward_mm':delta,'chosen_family_near_edge_hits_old_new':[n0,n1],'qualifies':bool(good)})
    cur=best=0;last=None
    for v in rows:
        cur=(cur+1 if last==v['block']-1 else 1)if v['qualifies']else 0;last=v['block'];best=max(best,cur)
    return {'connected_band_count':best,'pass':best>=c['min_connected_edge_bands'],'rows':rows}

def preflight(scene,prefix,config_data):
    c=cfg(config_data);o,P,R,N,A=native(scene,prefix);S,E,X,roles=native_marks(scene,prefix);D=o.data;V,T=mesh(scene.objects[prefix+' | '+FACE]);host=A['d33_attach_triangle'][:,0];root=P[:,0].astype(float);W=float(np.ptp(root[:,0]));xc=float(np.median(root[:,0]));yc=float(.5*(np.quantile(root[:,1],.10)+np.quantile(root[:,1],.90)));origin=np.array([xc,yc,0.]);H=(root[:,2]-root[:,2].min())/np.ptp(root[:,2]);side=int(c['side'])
    elig=(side*(root[:,0]-xc)>0)&(side*(root[:,0]-xc)<W*c['part_root_x_width'])&(root[:,1]<np.quantile(root[:,1],c['front_root_y_quantile']))&(H>c['high_root_min'])
    front=[];sc=[];votes=np.zeros(len(P),int);score=np.zeros(len(P),int);zrange=(np.quantile(root[:,2],c['edge_z_lo_quantile']),np.quantile(root[:,2],c['edge_z_hi_quantile']))
    for az,el in c['ordinary_views']:
        B=frame(az,el);grid,dep,hit=projection(S,P[:,:14],B,c['preflight_step'],margin=(c['max_motion_mm']*.001+.012));f,d=frontmost(P,R,B,grid,dep,hit);Z=np.asarray(grid['origin_xy'])[1]+grid['step']*np.arange(grid['ny']);mask=(f>=0)&hit&(Z[:,None]>=zrange[0])&(Z[:,None]<=zrange[1]);ids0=f[mask];n=np.bincount(ids0,minlength=len(P));votes+=(n>0);score+=n;front.append((az,el,B,grid,dep,hit,f));print('D49_H3_EXPOSED_VIEW',az,el,int((n>0).sum()),int(np.count_nonzero((n>0)&elig)),flush=True)
    visible=elig&(votes>=2);parents=np.unique(host[visible]);ps={int(k):int(score[visible&(host==k)].sum())for k in parents};group=component(parents,ps,T)
    # Exact rear-high foremost over-skin contributors, not arbitrary sampling.
    # Preserve them all before any candidate deformation; the final fine rear
    # rays still must show no newly exposed cells.
    rear_protected=np.zeros(len(P),bool)
    for az,el in c['rear_views']:
        B=frame(az,el);g,d,h=projection(S,P,B,c['preflight_step'],margin=(c['max_motion_mm']*.001+.012));f,_=frontmost(P,R,B,g,d,h);rear_protected[np.unique(f[(f>=0)&h])]=True;print('D49_H3_REAR_PROTECTED',az,el,int(rear_protected.sum()),flush=True)
    sel=elig&np.isin(host,group)&~rear_protected
    # Root-connected support in chosen parent group; no individual loose
    # spikes. Only one dominant part-side family, no posterior displacement.
    report={'decision':'HOLD','exposed_two_views':int(visible.sum()),'connected_parent_count':len(group),'actual_family_count':int(sel.sum()),'actual_exposed_family_count':int((sel&visible).sum()),'rear_protected':int(rear_protected.sum()),'visible_fraction_retained':float((sel&visible).sum()/max((visible&np.isin(host,group)).sum(),1)),'root_width_mm':W*1000}
    print('D49_H3_SELECTION',report,flush=True)
    if sel.sum()<c['min_family_curves']or (sel&visible).sum()<c['min_exposed_curves']or len(group)<c['min_connected_parents']or report['visible_fraction_retained']<c['min_exposed_retained']:return report,None
    I=np.flatnonzero(sel);cent=np.average(root[I],axis=0,weights=1+score[I]);dist=np.linalg.norm(root[I]-cent,axis=1);scale=max(float(np.quantile(dist,.90)),W*.025)
    weight=.72+.28*smooth(1-dist/(scale*1.15))
    p=P.astype(float);target=p.copy();t=np.linspace(0,1,P.shape[1])
    # Proper actual exposed part-side arc: advance forward above forehead,
    # move diagonally toward part while keeping lift moderate (no rear peak),
    # release outward near temple, then broad jaw-level return.
    crest=smooth((t-c['crest_start'])/c['crest_rise'])*(1-smooth((t-c['crest_hold'])/c['crest_ease']))
    release=smooth((t-.25)/.17)*(1-smooth((t-.53)/.22))
    lower=smooth((t-.49)/.20)*(1-.20*smooth((t-.84)/.16))
    tail=smooth((t-.72)/.28)
    target[I,:,0]+=side*W*weight[:,None]*(c['crest_inner']*crest[None,:]+c['side_release']*release[None,:]+c['jaw_return']*lower[None,:]+c['tip_return']*tail[None,:])
    target[I,:,1]+=W*weight[:,None]*(c['crest_forward']*crest[None,:]+c['jaw_forward']*lower[None,:]+c['tip_back']*tail[None,:])
    target[I,:,2]+=W*weight[:,None]*(c['crest_lift']*crest[None,:]+c['jaw_lift']*lower[None,:])
    target[:,:3]=p[:,:3];Q=P.copy();Q[I]=limit_length(P[I],target[I],c['max_turn_deg'])
    roots=[];lost=[];badroot=[];failed=[]
    arc0=np.linalg.norm(np.diff(P.astype(float),axis=1),axis=2).sum(1);arc1=np.linalg.norm(np.diff(Q.astype(float),axis=1),axis=2).sum(1)
    report['arc_error_mm']=float(abs(arc0-arc1).max()*1000);report['maximum_control_motion_mm']=float(np.linalg.norm(Q-P,axis=2).max()*1000)
    if report['arc_error_mm']>=.001 or report['maximum_control_motion_mm']>c['max_motion_mm']+.0002:return report,None
    # Actual changed-guide full strict clearance, no rescue attenuation; one
    # predeclared architecture stands or falls. Existing exact others retain
    # previous source certificate.
    for i in I:
        x=Q[i];r=R[i];sg,*_=S.sign(x[0]);roots.append(sg*1000)
        if not -.001<=sg<=.0001:badroot.append(int(i))
        if not S.hit(x[0],x[1]):lost.append(int(i))
        if E.hit(x[0],x[1])or not E.capsule(x[0],x[1],float(max(r[:2]))):failed.append((int(i),'root_eye'))
        ax,cap=contacts(x,r,X)
        if ax or cap:failed.append((int(i),ax,cap))
    report['changed_guide_physical']={'bad_roots':len(badroot),'lost':len(lost),'axis_capsule_failures':len(failed),'examples':failed[:15]};print('D49_H3_PHYSICAL_PREFLIGHT',report['changed_guide_physical'],flush=True)
    if badroot or lost or failed:return report,None
    shift=[]
    for az,el,B,g,d,h,f in front:
        q,_=frontmost(Q,R,B,g,d,h);r=edge_shift(f,q,h,g,B,sel,origin,side,zrange,c);shift.append({'view':[az,el],**r});print('D49_H3_VISIBLE_EDGE',az,el,'connected',r['connected_band_count'],'qualifies',r['pass'],flush=True)
    report['actual_visible_edges']=shift;report['visible_gate_pass']=sum(x['pass']for x in shift)>=c['min_ordinary_qualifying_views']
    if not report['visible_gate_pass']:return report,None
    # Complete strict rear test, no restoration/tweak after this single
    # selection. No newly exposed old-visible skin cells in either view.
    rear=[]
    for az,el in c['rear_views']:
        B=frame(az,el);g,d,h=projection(S,P,B,c['fine_step'],margin=(c['max_motion_mm']*.001+.015));aa,vv,_=raster(P,R,B,g,d,h);cc,ww,_=raster(Q,R,B,g,d,h);r,_=compare(aa,vv,cc,ww,h,c);r['pass']=bool(r['pass']and r['newly_exposed_skin_ray_samples']==0);rear.append({'view':[az,el],**r});print('D49_H3_STRICT_REAR',rear[-1],flush=True)
    report['rear']=rear
    if not all(x['pass']for x in rear):return report,None
    op=[]
    for az,el,side,B,g,m,d in opacity_context(scene,prefix):
        vis=m>0;ip=m>=2;pup=m==3;_,a,_=coverage((P,R),B,g,d,d,vis,vis);_,b,_=coverage((Q,R),B,g,d,d,vis,vis);r={'view':[az,el,side],'old_new_ap':[int((a&vis).sum()),int((b&vis).sum())],'added_ap':int((b&~a&vis).sum()),'added_IP':int((b&~a&ip).sum()),'pupil':int((b&pup).sum())};r['pass']=not(r['added_ap']or r['added_IP']or r['pupil']);op.append(r);print('D49_H3_OPAQUE',r,flush=True)
    report['opacity']=op
    if not all(x['pass']for x in op):return report,None
    assert np.array_equal(P[~sel],Q[~sel])and np.array_equal(P[:,:3],Q[:,:3])and np.array_equal(P[rear_protected],Q[rear_protected])
    report.update({'decision':'PASS','old_position_sha256':sha(P),'position_sha256':sha(Q),'radius_sha256':sha(R),'root_first3_exact':True,'carrier_mesh_hashes':X.marks,'limits':'Preflight exact foremost projected max-endpoint capsule IDs, actual coarse connected leading edge displacement in fixed orthographic model views, no personal fit or actual naturalness claim until matched native render. Exact roots/first3, arc radius count material and no dynamic claim.'})
    return report,Q
