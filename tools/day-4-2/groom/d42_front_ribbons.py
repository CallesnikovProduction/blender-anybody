"""Native two-family guide transport for a visible front ribbon plus underlock.

Uses existing guide family membership and editable native strand segments only.
A coherent target guide is designed over the full visible path; proper
per-segment direction transport preserves each strand's segment length and
native root/first exit, rather than rotating only terminal hooks. No photos,
new roots, density or pigment changes.
"""
from __future__ import annotations
import numpy as np,bpy,sys,json,math
from pathlib import Path
for parent in Path(__file__).resolve().parents:
    for p in (parent/'tools',parent/'repo'/'tools'):
        if (p/'day-3-4/groom/d34_layered_hair.py').is_file():
            for rel in ('day-3-3/groom','day-3-4/groom','day-3-9/groom'):sys.path.insert(0,str(p/rel))
            break
    else:continue
    break
from d34_layered_hair import Carrier,ROLES,FACE,SUPPORT,HAIR,choose,contacts,sha,smooth,stats
from d39_brow_infill import _read

def config_dict(c):return json.loads(Path(c).read_text())if isinstance(c,(str,Path))else dict(c)
def family_members(flow,face,support,cfg):
    root=flow[:,0];K=flow.shape[1];xc=.5*(face.lo[0]+face.hi[0]);yc=.5*(face.lo[1]+support.hi[1])
    h=(root[:,2]-root[:,2].min())/np.ptp(root[:,2]);mid=flow[:,K//2]
    phi=np.arctan2(mid[:,0]-xc,-(mid[:,1]-yc));front=smooth((np.cos(phi)+.15)/.78)
    side=np.sign(mid[:,0]-xc);n=int(cfg['sections']);phase=(phi+np.pi)/(2*np.pi)*n+.52*(h-.5)+.13*np.sin(3*phi+.6)
    ids=np.floor(phase).astype(int)%n;sub=phase-np.floor(phase)
    f=[]
    for g in np.unique(ids):
        I=np.flatnonzero(ids==g)
        if len(I)<len(flow)*.012 or float(np.mean(side[I]))*cfg['side']<.9:continue
        p=float(np.angle(np.mean(np.exp(1j*phi[I]))));fr=float(front[I].mean())
        f.append((int(g),I,p,fr))
    main=max((q for q in f if q[3]>=cfg['min_frontness']),key=lambda q:(len(q[1])*q[3]**2,-q[0]))
    # Immediately more posterior coherent family of the same side.
    under=min((q for q in f if abs(q[2])>abs(main[2]) and q[3]<main[3]),key=lambda q:abs(q[2]-main[2]))
    return main,under,sub,h

def direction_rotations(g,desired):
    a=np.diff(g,axis=0);b=np.diff(desired,axis=0);al=np.linalg.norm(a,axis=1);bl=np.linalg.norm(b,axis=1)
    assert min(al)>1e-6 and min(bl)>1e-6
    a/=al[:,None];b/=bl[:,None];cross=np.cross(a,b);sin=np.linalg.norm(cross,axis=1);cos=np.clip(np.sum(a*b,axis=1),-1,1);axis=np.zeros_like(cross);nonzero=sin>1e-10;axis[nonzero]=cross[nonzero]/sin[nonzero,None]
    for k in np.flatnonzero(~nonzero):
        if cos[k]>0:axis[k]=[0.,0.,1.]
        else:
            v=np.eye(3)[np.argmin(abs(a[k]))];q=np.cross(a[k],v);axis[k]=q/np.linalg.norm(q)
    return axis,np.arctan2(sin,cos)

def transport(P,axis,angle,amplitude):
    q=P.astype(float);out=q.copy()
    for j in range(3,q.shape[1]):
        v=q[:,j]-q[:,j-1];r=axis[j-1];a=angle[j-1]*amplitude
        dv=v*np.cos(a)[:,None]+np.cross(r,v)*np.sin(a)[:,None]+(v@r)[:,None]*r*(1-np.cos(a))[:,None]
        out[:,j]=out[:,j-1]+dv
    return out.astype('<f4')

def design(P,flow,face,support,cfg):
    main,under,sub,h=family_members(flow,face,support,cfg);W=float(face.hi[0]-face.lo[0]);t=np.arange(P.shape[1],dtype=float)/(P.shape[1]-1)
    q=P.astype(float);out=P.copy();plans=[];side=float(cfg['side'])
    # Smooth full-path shape; old first controls remain exact. The overlock
    # acquires earlier directional diagonal sweep and a lower inward return.
    # The neighboring underlock retreats behind it rather than obscuring a
    # short raised knot. All offsets are relative to the existing native width.
    early=smooth((t-.09)/.25)*(1-smooth((t-.40)/.30));late=np.clip((t-.53)/.47,0,1)
    down=smooth((t-.32)/.68);rear=smooth((t-.42)/.58)
    for label,info in [('front',main),('under',under)]:
        gid,I,ph,fr=info;g=np.median(q[I],axis=0);target=g.copy()
        if label=='front':
            target[:,0]+=side*W*(cfg['front_diagonal']*early+cfg['front_round_out']*np.sin(np.pi*late)**2-cfg['front_return']*late**cfg['return_power'])
            target[:,1]-=W*(cfg['front_forward']*(.60*early+.40*down)+cfg['front_lower_forward']*np.sin(np.pi*late/2)**2)
            target[:,2]+=W*(cfg['front_arch_z']*early+cfg['front_tip_lift']*late**2)
        else:
            target[:,0]-=side*W*cfg['under_inset']*rear
            target[:,1]+=W*cfg['under_back']*down
            target[:,2]-=W*cfg['under_drop']*rear
        target[:3]=g[:3]
        axes,angle=direction_rotations(g,target)
        weight=(.72+.28*smooth(np.minimum(sub[I],1-sub[I])/.18))*(.94+.06*smooth((h[I]-.2)/.7))
        if label=='under':weight*=cfg['under_strength']
        out[I]=transport(P[I],axes,angle,weight)
        plans.append({'label':label,'gid':gid,'indices':I,'axis':axes,'angle':angle,'weight':weight,'phi':ph,'guide_old':g,'guide_target':target})
    return out,plans

def apply_front_ribbons(scene,prefix='D42',config=None,allow_held_diagnostic=False):
    cfg=config_dict(config);choose(scene);get=lambda n:scene.objects[prefix+' | '+n];o=get(HAIR);d=o.data
    assert o.type=='CURVES'and len(o.users_scene)==1 and d.users==1 and not o.modifiers and not o.animation_data
    P,R,N,A=_read(o);src=next(s for s in bpy.data.scenes if s.name.startswith(f"{cfg['flow_scene_index']:02d} |"));flow,R0,N0,A0=_read(src.objects[cfg['flow_prefix']+' | '+HAIR]);assert P.shape==flow.shape and np.array_equal(N,N0)and np.array_equal(R,R0)
    # Group identity uses stable curve IDs, not remapped carrier triangle ID.
    face=Carrier([get(FACE)]);sup=Carrier([get(SUPPORT)]);skin=Carrier([get(FACE),get(SUPPORT)]);all_surface=Carrier([get(n)for n in ROLES]);proposal,plans=design(P,flow,face,sup,cfg);Q=P.copy()
    group={int(i):(plan,j)for plan in plans for j,i in enumerate(plan['indices'])}
    roots=[];lost=[];failed=[];strn={x['label']:[]for x in plans}
    for i in range(len(P)):
        if i%4000==0:print('D42_FRONT_RIBBON_CLEARANCE',i,len(P),flush=True)
        sg,_,_,_,_=skin.sign(P[i,0]);roots.append(sg*1000)
        if not skin.hit(P[i,0],P[i,1]):lost.append(i)
        if i not in group:
            a,m=contacts(P[i],R[i],all_surface)
            if a or m:failed.append([i,a,m])
            continue
        plan,j=group[i]
        for k in (1.,.8,.6,.4,.2,0.):
            cand=proposal[i]if k==1 else transport(P[i:i+1],plan['axis'],plan['angle'],np.array([plan['weight'][j]*k]))[0]
            a,m=contacts(cand,R[i],all_surface)
            if not(a or m):Q[i]=cand;strn[plan['label']].append(k);break
        else:failed.append([i,a,m]);strn[plan['label']].append(-1.)
    z=np.asarray(roots);bad=int(np.count_nonzero((z>.10)|(z<-1.)))
    assert np.array_equal(P[:,:3],Q[:,:3]);non=np.ones(len(P),bool);non[list(group)]=False;assert np.array_equal(P[non],Q[non])
    ol=np.linalg.norm(np.diff(P.astype(float),axis=1),axis=2).sum(1);nl=np.linalg.norm(np.diff(Q.astype(float),axis=1),axis=2).sum(1);ds=float(np.max(abs(ol-nl))*1000)
    reports={}
    for plan in plans:
        I=plan['indices'];t0=P[I,-1]-P[I,-2];t1=Q[I,-1]-Q[I,-2];rad=np.array([np.sin(plan['phi']),-np.cos(plan['phi']),0.])
        s=np.array(strn[plan['label']]);reports[plan['label']]={'native_guide_family':int(plan['gid']),'count':len(I),'strength_counts':{str(k):int((s==k).sum())for k in np.unique(s)},'median_tip_xyz_model_mm_old_new':[np.median(P[I,-1],0).astype(float).tolist(),np.median(Q[I,-1],0).astype(float).tolist()],'upward_tail_fraction_old_new':[float(np.mean(t0[:,2]>0)),float(np.mean(t1[:,2]>0))],'radial_return_fraction_old_new':[float(np.mean(t0@rad<0)),float(np.mean(t1@rad<0))],'max_direction_rotation_deg':float(np.max(plan['angle'])*180/np.pi)}
        reports[plan['label']]['median_tip_xyz_model_mm_old_new']=[[x*1000 for x in row]for row in reports[plan['label']]['median_tip_xyz_model_mm_old_new']]
    accepted=all((np.asarray(v)>=.6).mean()>=.9 for v in strn.values())
    front=reports['front'];under=reports['under'];fbase,fnew=front['median_tip_xyz_model_mm_old_new'];ubase,unew=under['median_tip_xyz_model_mm_old_new']
    style_diag=front['radial_return_fraction_old_new'][1]>=.35 and front['upward_tail_fraction_old_new'][1]<=.55 and abs(fnew[2]-fbase[2])<25 and unew[1]>ubase[1]+2
    decision='PASS'if not(failed or lost or bad) and accepted and ds<.001 and style_diag else 'HOLD'
    rec={'decision':decision,'full_native_contacts_pass':not(failed or lost or bad),'count':len(P),'changed_curves':int(np.any(P!=Q,axis=(1,2)).sum()),'first3_exact':True,'nonselected_exact':True,'radius_sha256':sha(R),'old_position_sha256':sha(P),'position_sha256':sha(Q),'root_first_exit_sha256':sha(Q[:,:2]),'max_length_delta_model_mm':ds,'max_point_shift_mm':float(np.linalg.norm(P-Q,axis=2).max()*1000),'root_signed_mm':stats(z),'floating_buried':bad,'lost_exit':len(lost),'axis_failed':sum(len(x[1])for x in failed),'capsule_failed':sum(len(x[2])for x in failed),'failed_examples':failed[:10],'family_diagnostics':reports,'style_diagnostic_pass':style_diag,'carrier_mesh_hashes':all_surface.marks,'material_exact':d.materials[0].name}
    print('D42_FRONT_RIBBONS',rec,flush=True)
    # A separately labeled held diagnostic may be saved only if ALL physical
    # and local-preservation gates passed; never change the decision.
    if decision!='PASS' and not(allow_held_diagnostic and rec['full_native_contacts_pass'] and accepted and ds<.001):return rec
    d.attributes['position'].data.foreach_set('vector',Q.reshape(-1,3).ravel());d.update_tag()
    P2,R2,N2,A2=_read(o);assert np.array_equal(P2,Q)and np.array_equal(R2,R)and np.array_equal(N2,N)and all(np.array_equal(A[k],A2[k])for k in A if k!='position')
    return rec
