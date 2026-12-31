from __future__ import annotations
import numpy as np,sys,json,hashlib
from pathlib import Path
from mathutils import Vector
for parent in Path(__file__).resolve().parents:
    for q in (parent/'tools',parent/'repo'/'tools'):
        if (q/'day-4-4/groom/d44_coherent_bundles.py').is_file():
            sys.path.insert(0,str(q/'day-4-4/groom'))
            for z in ('day-3-3/groom','day-3-4/groom','day-3-9/groom','day-3-2/groom'):sys.path.insert(0,str(q/z))
            break
    else:continue
    break
from d44_coherent_bundles import smooth,normalize,cluster,guide_geometry,limit_length,sha,cfg_dict
from d34_layered_hair import Carrier,ROLES,FACE,SUPPORT,choose,contacts,stats
from d39_brow_infill import _read
import d32_aperture_groom_probe as d
HAIR='Scalp • strand groom'

def projection(skin,P,B,step,margin=.025):
    z=P.reshape(-1,3)@B;lo=np.floor((z[:,:2].min(0)-margin)/step)*step;hi=np.ceil((z[:,:2].max(0)+margin)/step)*step;n=np.rint((hi-lo)/step).astype(int)+1
    r,u,v=B.T;nx,ny=map(int,n);front=float((skin.v@v).max()+.05);base=Vector(front*v);D=Vector(-v)
    depth=np.full((ny,nx),-np.inf);hit=np.zeros((ny,nx),bool)
    for j in range(ny):
        row=base+Vector(u*(lo[1]+j*step))
        for i in range(nx):
            p,_,_,_=skin.tree.ray_cast(row+Vector(r*(lo[0]+i*step)),D,1.)
            if p is not None:depth[j,i]=float(p.dot(Vector(v)));hit[j,i]=True
    return {'origin_xy':lo.tolist(),'step':step,'nx':nx,'ny':ny},depth,hit

def footprints(P,R,B,grid,depth,hit):
    lo=np.asarray(grid['origin_xy']);step=grid['step'];nx,ny=grid['nx'],grid['ny'];N=nx*ny;K=P.shape[1]-1;parts=[];dd=depth.ravel();hh=hit.ravel()
    for start in range(0,len(P),500):
        p=P[start:start+500].astype(float)@B;a=p[:,:-1].reshape(-1,3);v=(p[:,1:]-p[:,:-1]).reshape(-1,3);rad=np.maximum(R[start:start+500,:-1],R[start:start+500,1:]).ravel();cnt=np.maximum(2,np.ceil(np.linalg.norm(v[:,:2],axis=1)/(step*.56)).astype(int)+1)
        ii,jj=np.where(np.arange(cnt.max())[None,:]<cnt[:,None]);t=jj/(cnt[ii]-1);z=a[ii]+v[ii]*t[:,None];xy=np.rint((z[:,:2]-lo)/step).astype(int);valid=(xy[:,0]>=0)&(xy[:,0]<nx)&(xy[:,1]>=0)&(xy[:,1]<ny);ii,z,xy=ii[valid],z[valid],xy[valid];pix=xy[:,1]*nx+xy[:,0];valid=(~hh[pix])|(z[:,2]+rad[ii]>dd[pix]+1e-8);fib=start+ii[valid]//K;parts.append(np.unique(fib.astype(np.int64)*N+pix[valid]))
    key=np.concatenate(parts);pix=key%N;fib=key//N;return fib,pix,np.bincount(pix,minlength=N)

def hierarchy(P,cfg,protected):
    q=P.astype(float);K=P.shape[1];t=np.arange(K)/(K-1);W=float(np.ptp(q[:,0,0]));origin=np.array([np.median(q[:,0,0]),.5*(np.quantile(q[:,0,1],.10)+np.quantile(q[:,0,1],.90)),np.quantile(q[:,0,2],.40)])
    labels,second,confidence=cluster(q,cfg);data=[]
    for gi in range(labels.max()+1):
        I=np.flatnonzero(labels==gi);G,T,u,v,width,depth=guide_geometry(q,I,cfg,origin);front=float(smooth((origin[1]-G[K//2,1]+.05*W)/(.36*W)));rad=normalize(np.r_[np.mean(G[int(.55*K):,0:2],axis=0)-origin[:2],0.]);side=np.sign(G[K//2,0]-origin[0]);tail=float((G[-1]-G[-2])@rad)
        data.append((gi,I,G,u,v,width,front,rad,side,tail))
    choices=[x for x in data if x[6]>.50 and x[8]*cfg['style_side']>0];assert choices
    lead=max(choices,key=lambda x:len(x[1])*x[6]*(.5+max(0.,x[9])/(W*.025)))
    target=q.copy();primary=np.zeros(len(q),bool);front_mask=np.zeros(len(q),bool);lead_mask=np.zeros(len(q),bool)
    for gi,I,G,u,v,width,front,rad,side,tail in data:
        dif=q[I]-G[None,:,:];du=np.sum(dif*u[None,:,:],2);dv=np.sum(dif*v[None,:,:],2);r0=G-origin;r0[:,2]=np.maximum(r0[:,2],0);sign=np.where(np.sum(v*r0,1)>=0,1.,-1.);score=np.median(dv[:,int(.28*K):int(.72*K)]*sign[None,int(.28*K):int(.72*K)],axis=1)
        frac=cfg['rear_primary_fraction']+(cfg['front_primary_fraction']-cfg['rear_primary_fraction'])*front;select=(score>=np.quantile(score,1-frac))&~protected[I];J=I[select]
        if not len(J):continue
        primary[J]=True
        if front>.50:front_mask[J]=True
        if gi==lead[0]:lead_mask[J]=True
        h=float(np.clip((np.median(q[I,0,2])-q[:,0,2].min())/np.ptp(q[:,0,2]),0,1));env=smooth((t-(.12+.05*h))/.23)*(1-.32*smooth((t-(.74+.10*(1-h)))/(.26-.10*(1-h))))
        delta=np.zeros((len(J),K,3),float);a=du[select];b=dv[select]
        if front>.45:
            contract=cfg['front_contract']*(.75+.25*front);delta-=contract*env[None,:,None]*a[:,:,None]*u[None,:,:]
            tangent=np.array([-rad[1],rad[0],0.]);tangent*=1 if tangent[1]<=0 else -1
            early=smooth((t-.10)/.22)*(1-smooth((t-.46)/.30));delta+=W*cfg['diagonal_sweep']*front*early[None,:,None]*tangent[None,None,:]
            if gi==lead[0]:
                late=np.clip((t-.55)/.45,0,1);dr=W*cfg['front_round_out']*np.sin(np.pi*late)**2;delta+=dr[None,:,None]*rad[None,None,:]
        else:
            phi=np.arctan2(rad[0],-rad[1]);ang=np.deg2rad(cfg['rear_roll_deg'])*(.65+.35*h)*np.tanh(2.2*np.sin(phi+.7*h))*env;co=np.cos(ang);si=np.sin(ang)
            delta+=((a*co-b*si-a)[:,:,None]*u[None,:,:]+(a*si+b*co-b)[:,:,None]*v[None,:,:])
        length=np.linalg.norm(delta,axis=2);delta*=np.minimum(1,cfg['max_shift_width']*W/np.maximum(length,1e-12))[:,:,None];target[J]=q[J]+delta
    target[:,:3]=q[:,:3];Q=limit_length(P,target,cfg['max_turn_deg']);Q[~primary]=P[~primary]
    # Proper descending radial-plane bend of exterior primary leader only.
    # Exact original segment lengths, no upward hook; per-fiber displacement cap.
    rad=lead[7];I=np.flatnonzero(lead_mask)
    if len(I):
        base=Q[I].astype(float);V=np.diff(base,axis=1);end_angle=np.arctan2(-V[:,-1,2],V[:,-1]@rad);turn=np.clip(1.73-end_angle,0,1.65);axis=normalize(np.cross(rad,np.array([0.,0.,-1.])))
        def bend(scale):
            out=base.copy()
            for j in range(3,K):
                a=turn*scale*smooth((j/(K-1)-.81)/.19);vv=V[:,j-1];vv2=vv*np.cos(a)[:,None]+np.cross(axis,vv)*np.sin(a)[:,None]+(vv@axis)[:,None]*axis*(1-np.cos(a))[:,None];out[:,j]=out[:,j-1]+vv2
            return out
        cap=(float(cfg['max_point_shift_mm'])-.005)*.001;out=base.copy();unresolved=np.ones(len(I),bool)
        for f in (1.,.98,.96,.94,.92,.90,.85,.80,.70,.60,.50,0.):
            cand=bend(np.full(len(I),f));ok=unresolved&(np.linalg.norm(cand-P[I],axis=2).max(1)<=cap)
            out[ok]=cand[ok];unresolved[ok]=False
        assert not unresolved.any();Q[I]=out.astype('<f4')
    assert np.array_equal(P[:,:3],Q[:,:3]);target=Q.astype(float)
    return Q,target,primary,front_mask,lead_mask,rad,int(lead[0])

def macro_bad(oldc,newc,skin,cfg):
    return ((skin&(oldc>=cfg['macro_budget_min'])&(newc<np.floor(oldc*cfg['macro_retention'])))|((oldc>=3)&(newc==0)&skin)|((~skin)&(oldc>=8)&(newc==0)))

def blocksum(x,b):
    h,w=x.shape;H=(h+b-1)//b*b;W=(w+b-1)//b*b;z=np.zeros((H,W),x.dtype);z[:h,:w]=x;return z.reshape(H//b,b,W//b,b).sum((1,3))
def largest_component(mask):
    H,W=mask.shape;done=np.zeros_like(mask);mx=0
    for y,x in zip(*np.where(mask)):
        if done[y,x]:continue
        st=[(y,x)];done[y,x]=True;n=0
        while st:
            a,b=st.pop();n+=1
            for c,e in ((a-1,b),(a+1,b),(a,b-1),(a,b+1)):
                if 0<=c<H and 0<=e<W and mask[c,e]and not done[c,e]:done[c,e]=True;st.append((c,e))
        mx=max(mx,n)
    return int(mx)
def fine_setup(P,R,skin,B,cfg):
    grid,depth,hit=projection(skin,P,B,cfg['fine_step']);raw=np.ones_like(hit);rd=np.full_like(depth,-np.inf);A,V,_=d.coverage((P,R),B,grid,rd,depth,raw,hit)
    return (grid,depth,hit,raw,rd,A,V)
def fine_compare(P,R,B,fine,cfg):
    grid,depth,hit,raw,rd,A,V=fine;C,W,_=d.coverage((P,R),B,grid,rd,depth,raw,hit);b=int(cfg['block_size']);den=blocksum(hit.astype(int),b);a=blocksum((V&hit).astype(int),b);c=blocksum((W&hit).astype(int),b);x=a/np.maximum(den,1);y=c/np.maximum(den,1)
    core=(den>=b*b*.45)&(x>=cfg['old_block_min']);loss=x-y;bad=core&(loss>cfg['new_block_loss'])&(y<cfg['new_block_ratio']*x);mx=largest_component(bad);fraction=float(bad.sum()/max(core.sum(),1));skin_ret=float(W.sum()/max(V.sum(),1));sil_ret=float(C.sum()/max(A.sum(),1))
    good=skin_ret>=cfg['min_skin_retention'] and sil_ret>=cfg['min_silhouette_retention'] and fraction<=cfg['max_bad_block_fraction']and mx<=cfg['max_gap_blocks']
    return {'pass':bool(good),'skin_ray_old_new':[int(V.sum()),int(W.sum())],'silhouette_ray_old_new':[int(A.sum()),int(C.sum())],'skin_retention':skin_ret,'silhouette_retention':sil_ret,'core_blocks':int(core.sum()),'bad_blocks':int(bad.sum()),'bad_block_fraction':fraction,'largest_bad_connected_blocks':mx,'newly_exposed_skin_ray_samples':int((V&~W&hit).sum())},bad

def bad_to_macro(bad,finegrid,macrogrid,b):
    yy,xx=np.where(bad);out=set();fl=np.asarray(finegrid['origin_xy']);ml=np.asarray(macrogrid['origin_xy']);fs=finegrid['step'];ms=macrogrid['step'];nx,ny=macrogrid['nx'],macrogrid['ny']
    for y,x in zip(yy,xx):
        lo=np.floor((fl+fs*np.array([x*b,y*b])-ml)/ms).astype(int)-1;hi=np.ceil((fl+fs*np.array([(x+1)*b,(y+1)*b])-ml)/ms).astype(int)+1
        for i in range(max(0,lo[0]),min(nx-1,hi[0])+1):
            for j in range(max(0,lo[1]),min(ny-1,hi[1])+1):out.add(j*nx+i)
    return np.asarray(sorted(out),int)

def apply_hierarchical_groom(scene,prefix,config):
    cfg=cfg_dict(config);choose(scene);get=lambda n:scene.objects[prefix+' | '+n];o=get(HAIR);D=o.data;assert len(o.users_scene)==1 and D.users==1 and not o.modifiers and o.parent is None and D.surface is None
    P,R,N,A=_read(o);roles=tuple(r for r in ROLES if prefix+' | '+r in scene.objects);skin=Carrier([get(r)for r in roles if r in ROLES[:5]]);eyes=Carrier([get(r)for r in roles if r in ROLES[5:]]);allc=Carrier([get(r)for r in roles]);protect=np.zeros(len(P),bool);data=[]
    for az,el in cfg['rear_views']:
        B=d.frame(az,el);mg,md,mh=projection(skin,P,B,cfg['macro_step']);fib,pix,count=footprints(P,R,B,mg,md,mh);low=(count>0)&(count<=cfg['veil_sparse_count'])&mh.ravel();protect[np.unique(fib[low[pix]])]=True;data.append({'view':[az,el],'B':B,'macro':(mg,md,mh),'old':(fib,pix,count)})
    Q0,target,primary,front,lead,rad,leader=hierarchy(P,cfg,protect);Q=P.copy();factors=np.zeros(len(P));roots=[];lost=[];badroot=[];failed=[]
    for i,(p,r)in enumerate(zip(P,R)):
        if i%4000==0:print('D45_HIERARCHY_CLEARANCE',i,len(P),flush=True)
        sg,*_=skin.sign(p[0]);roots.append(sg*1000)
        if sg>.0001 or sg<-.001:badroot.append(i)
        if not skin.hit(p[0],p[1]):lost.append(i)
        if eyes.hit(p[0],p[1])or not eyes.capsule(p[0],p[1],float(max(r[:2]))):failed.append((i,'root_eye'))
        for k in ((1.,.75,.50,.25,0.) if primary[i] else (0.,)):
            cand=Q0[i]if k==1 else (p if k==0 else limit_length(p[None],p[None].astype(float)+k*(target[i:i+1]-p[None]),cfg['max_turn_deg'])[0]);ax,cap=contacts(cand,r,allc)
            if not(ax or cap):Q[i]=cand;factors[i]=k;break
        else:failed.append((i,ax,cap))
    assert np.array_equal(P[:,:3],Q[:,:3])and np.array_equal(P[protect],Q[protect]);reports=[];restore=set()
    for item in data:
        B=item['B'];mg,md,mh=item['macro'];fib,pix,oldc=item['old'];nf,npix,newc=footprints(Q,R,B,mg,md,mh);mb=macro_bad(oldc,newc,mh.ravel(),cfg);restore.update(fib[mb[pix]].tolist());fine=fine_setup(P,R,skin,B,cfg);item['fine']=fine;rec,bad=fine_compare(Q,R,B,fine,cfg);item['first']=rec
        if not rec['pass']:
            ids=bad_to_macro(bad,fine[0],mg,cfg['block_size']);restore.update(fib[np.isin(pix,ids)].tolist())
    restore=np.array(sorted(restore),int);restore=restore[np.any(P[restore]!=Q[restore],axis=(1,2))]if len(restore)else restore
    first_reports=[x['first']for x in data]
    if len(restore):
        for i in restore:
            ax,cap=contacts(P[i],R[i],allc)
            if ax or cap:failed.append((int(i),ax,cap))
        Q[restore]=P[restore];factors[restore]=0
    for item in data:
        rec,_=fine_compare(Q,R,item['B'],item['fine'],cfg)if len(restore)else(item['first'],None);reports.append({'view':item['view'],'initial':item['first'],'final':rec})
    moved=np.linalg.norm(Q-P,axis=2)*1000;arc=lambda p:np.linalg.norm(np.diff(p.astype(float),axis=1),axis=2).sum(1);err=float(np.max(abs(arc(P)-arc(Q)))*1000);tail0=(P[lead,-1]-P[lead,-2])@rad;tail1=(Q[lead,-1]-Q[lead,-2])@rad
    lead_changed=float(np.mean(factors[lead]>=.50))if lead.any()else 0.;frchange=float(np.mean(factors[front]>=.50))if front.any()else 0.;return_fraction=float(np.mean(tail1<0))if lead.any()else 0.;style_ok=lead_changed>=cfg['min_lead_retained']and frchange>=cfg['min_front_retained']and return_fraction>=cfg['min_return_fraction']and np.median(moved[lead,10:])>=cfg['min_lead_move_mm']
    physical=not(failed or lost or badroot);cov=all(x['final']['pass']for x in reports);decision='PASS'if physical and cov and style_ok and err<.001 and moved.max()<=cfg['max_point_shift_mm']else'HOLD'
    rec={'decision':decision,'physical_pass':physical,'coverage_pass':cov,'style_diagnostic_pass':bool(style_ok),'count':len(P),'coverage_reserved_exact':int(protect.sum()),'primary_count':int(primary.sum()),'front_primary_count':int(front.sum()),'lead_group':leader,'lead_primary_count':int(lead.sum()),'changed_curves':int(np.any(P!=Q,axis=(1,2)).sum()),'coverage_repair_restored':len(restore),'strength_counts':{str(x):int((factors==x).sum())for x in np.unique(factors)},'lead_and_front_retained_fraction':[lead_changed,frchange],'lead_radial_return_old_new':[float(np.mean(tail0<0))if len(tail0)else 0.,return_fraction],'lead_median_motion_mm':float(np.median(moved[lead,10:]))if lead.any()else 0.,'movement_max_mm':float(moved.max()),'arc_error_mm':err,'old_position_sha256':sha(P),'position_sha256':sha(Q),'radius_sha256':sha(R),'root_first3_exact':bool(np.array_equal(Q[:,:3],P[:,:3])),'coverage':reports,'root_signed_mm':stats(roots),'lost_first_exit':len(lost),'bad_roots':len(badroot),'axis_or_radius_failures':len(failed),'failure_examples':failed[:10],'carrier_mesh_hashes':allc.marks,'limits':'Static piecewise native control segments, actual skin and ocular max-radius physical; subpixel projection max endpoint radius geometric coverage, not radiance or hair-hair/spline/animation proof.'}
    print('D45_HIERARCHY_RESULT',rec,flush=True)
    if decision!='PASS':return rec
    D.attributes['position'].data.foreach_set('vector',Q.reshape(-1,3).ravel());D.update_tag();p,r,n,a=_read(o);assert np.array_equal(p,Q)and np.array_equal(r,R)and np.array_equal(n,N)and all(np.array_equal(a[k],A[k])for k in A if k!='position');return rec
