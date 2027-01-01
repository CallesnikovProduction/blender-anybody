from __future__ import annotations
import json,sys,hashlib
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector
for parent in Path(__file__).resolve().parents:
    for q in (parent/'tools',parent/'repo'/'tools'):
        if (q/'day-4-5/groom/d45_hierarchical_groom.py').is_file():
            for z in ('day-4-5/groom','day-4-4/groom','day-3-4/groom','day-3-9/groom','day-3-3/groom','day-3-2/groom'):sys.path.insert(0,str(q/z))
            break
    else:continue
    break
else:raise RuntimeError('Missing prior native helpers')
from d34_layered_hair import Carrier,ROLES,FACE,SUPPORT,choose,contacts,smooth,stats,sha
from d39_brow_infill import _read
from d45_hierarchical_groom import projection,blocksum,largest_component
from d32_aperture_groom_probe import frame
HAIR='Scalp • strand groom'
def cfg(c):return json.loads(Path(c).read_text())if isinstance(c,(str,Path))else dict(c)
def interp(knots,xyz,t):
    v=np.asarray(xyz,float);k=np.asarray(knots,float);m=np.empty_like(v);m[0]=(v[1]-v[0])/(k[1]-k[0]);m[-1]=(v[-1]-v[-2])/(k[-1]-k[-2]);m[1:-1]=(v[2:]-v[:-2])/(k[2:,None]-k[:-2,None]);i=np.clip(np.searchsorted(k,t,side='right')-1,0,len(k)-2);d=k[i+1]-k[i];u=((t-k[i])/d)[:,None];return (2*u**3-3*u**2+1)*v[i]+(u**3-2*u**2+u)*d[:,None]*m[i]+(-2*u**3+3*u**2)*v[i+1]+(u**3-u**2)*d[:,None]*m[i+1]
def rails(P,face,support,c):
    q=P.astype(float);K=P.shape[1];t=np.linspace(0,1,K);W=float(face.hi[0]-face.lo[0]);xc=.5*(face.lo[0]+face.hi[0]);yc=.5*(face.lo[1]+support.hi[1]);zc=float(face.lo[2]);root=q[:,0];h=(root[:,2]-root[:,2].min())/max(np.ptp(root[:,2]),1e-8);mid=q[:,int(round(c['front_sample']*(K-1)))];side=np.sign(mid[:,0]-xc);side[side==0]=1
    front=smooth((yc-W*c['front_boundary']-mid[:,1])/(W*c['front_transition']));T=q.copy();tone=np.zeros(len(q));outer=smooth((h-c['outer_height_min'])/c['outer_height_width']);k=np.asarray(c['rail_knots']);env=smooth((t-c['start'])/c['ramp']);env[:3]=0;frontids=front>.72
    for sgn in (-1,1):
        I=np.flatnonzero(side==sgn);o=outer[I];f=front[I];assert np.count_nonzero(frontids[I])>100
        hi=I[(f>.72)&(o>.58)];lo=I[(f>.72)&(o<.62)];assert len(hi)>50 and len(lo)>50,(len(hi),len(lo))
        oldhi=np.median(q[hi],axis=0);oldlo=np.median(q[lo],axis=0)
        design=[];oldmed=[]
        for name,old in [('outer',oldhi),('under',oldlo)]:
            r=np.asarray(c['rails'][str(sgn)][name],float)
            v=np.column_stack((xc+sgn*r[:,0]*W,face.lo[1]+r[:,1]*W,zc+r[:,2]*W));v[:2]=np.column_stack([np.interp(k[:2],t,old[:,j])for j in range(3)])
            design.append(interp(k,v,t));oldmed.append(old)
        delta0=design[0]-oldmed[0];delta1=design[1]-oldmed[1];d=(o[:,None,None]*delta0[None]+(1-o)[:,None,None]*delta1[None])*f[:,None,None]*env[None,:,None]
        z=q[I,:,2];eye=smooth((z-(zc+.50*W))/(.15*W))*(1-smooth((z-(zc+.91*W))/(.12*W)));inward=np.maximum(0,-sgn*d[:,:,0]);d[:,:,0]+=sgn*inward*eye*f[:,None]
        T[I]+=d
        ang=np.arctan2(sgn*(root[I,0]-xc),-(root[I,1]-yc));u=(root[I,1]-root[:,1].min())/max(np.ptp(root[:,1]),1e-8);center=np.asarray(c['highlight_centers'][str(sgn)]);width=float(c['highlight_width']);band=np.maximum(np.exp(-((u-center[0])/width)**2),c['secondary_highlight']*np.exp(-((u-center[1])/(width*.72))**2));tone[I]=np.clip(.19+.22*o+.13*(1-f)+.51*band*f*(.45+.55*o)+.06*np.cos(ang*1.7+.3),.08,.97)
    phi=np.arctan2(mid[:,0]-xc,-(mid[:,1]-yc));tg=np.column_stack((np.cos(phi),np.sin(phi),np.zeros(len(q))));re=(1-front)*outer*(.6+.4*np.cos(phi));a=(c['rear_shear']*W*re*np.sin(1.7*phi+.8*h))[:,None]*np.sin(np.pi*np.clip((t-.35)/.60,0,1))[None,:]**2;T+=tg[:,None,:]*a[:,:,None];T[:,:3]=q[:,:3]
    shift=np.linalg.norm(T-q,axis=2).max(1);sc=np.minimum(1,c['max_point_shift_mm']*.001/np.maximum(shift,1e-12));T=q+(T-q)*sc[:,None,None];T[:,:3]=q[:,:3]
    return T.astype('<f4'),tone.astype('<f4'),frontids,outer,side

def raster(P,R,B,grid,depth,hit,watch=None,watch_visible=False):
    lo=np.asarray(grid['origin_xy']);step=float(grid['step']);nx,ny=grid['nx'],grid['ny'];K=P.shape[1]-1;raw=np.zeros(nx*ny,bool);vis=np.zeros_like(raw);marked=np.zeros(len(P),bool);dd=depth.ravel();hh=hit.ravel();ww=None if watch is None else watch.ravel()
    for st in range(0,len(P),180):
        xx=P[st:st+180].astype(float)@B;a=xx[:,:-1].reshape(-1,3);v=(xx[:,1:]-xx[:,:-1]).reshape(-1,3);rad=np.maximum(R[st:st+180,:-1],R[st:st+180,1:]).ravel()/step;a[:,:2]=(a[:,:2]-lo)/step;v[:,:2]/=step
        z=a[:,:2]+v[:,:2];mi=np.maximum(np.ceil(np.minimum(a[:,:2],z)-rad[:,None]).astype(int),0);ma=np.minimum(np.floor(np.maximum(a[:,:2],z)+rad[:,None]).astype(int),np.array([nx-1,ny-1]));sz=np.maximum(ma-mi+1,0);count=sz[:,0]*sz[:,1];ix=np.repeat(np.arange(len(count)),count)
        if not len(ix):continue
        offset=np.arange(len(ix))-np.repeat(np.cumsum(count)-count,count);xy=np.column_stack((mi[ix,0]+offset%sz[ix,0],mi[ix,1]+offset//sz[ix,0]));pix=xy[:,1]*nx+xy[:,0];ev=v[ix,:2];frac=np.clip(np.sum((xy-a[ix,:2])*ev,axis=1)/np.maximum(np.sum(ev*ev,1),1e-18),0,1);near=a[ix,:2]+ev*frac[:,None];dist2=np.sum((xy-near)**2,1);ok=dist2<=rad[ix]**2;dep=a[ix,2]+frac*v[ix,2]+step*np.sqrt(np.maximum(rad[ix]**2-dist2,0));raw[pix[ok]]=True;good=ok&hh[pix]&(dep>dd[pix]+1e-8);vis[pix[good]]=True
        if ww is not None:marked[st+ix[ok&ww[pix]&((good|~hh[pix]) if watch_visible else True)]//K]=True
    return raw.reshape(ny,nx),vis.reshape(ny,nx),marked

def compare(A,V,C,W,hit,c):
    b=int(c['block_size']);den=blocksum(hit.astype(int),b);old=blocksum(V.astype(int),b);new=blocksum(W.astype(int),b);x=old/np.maximum(den,1);y=new/np.maximum(den,1);core=(den>=b*b*.45)&(x>=c['old_block_min']);bad=core&(x-y>c['new_block_loss'])&(y<c['new_block_ratio']*x);mx=largest_component(bad);fraction=float(bad.sum()/max(core.sum(),1));skin_ret=float(W.sum()/max(V.sum(),1));sil_ret=float(C.sum()/max(A.sum(),1));passed=skin_ret>=c['min_skin_retention'] and sil_ret>=c['min_silhouette_retention'] and fraction<=c['max_bad_block_fraction']and mx<=c['max_gap_blocks'];rep={'pass':bool(passed),'skin_ray_old_new':[int(V.sum()),int(W.sum())],'silhouette_ray_old_new':[int(A.sum()),int(C.sum())],'skin_retention':skin_ret,'silhouette_retention':sil_ret,'core_blocks':int(core.sum()),'bad_blocks':int(bad.sum()),'bad_block_fraction':fraction,'largest_bad_connected_blocks':mx,'newly_exposed_skin_ray_samples':int((V&~W&hit).sum())};mask=np.repeat(np.repeat(bad,b,0),b,1)[:hit.shape[0],:hit.shape[1]]&(V&~W)
    if not passed and (skin_ret<c['min_skin_retention']or sil_ret<c['min_silhouette_retention']):mask|=(V&~W)|(A&~C)
    return rep,mask

def shader(o,tone,prefix,c):
    d=o.data;assert d.attributes.get('d46_ribbon_tone') is None;attr=d.attributes.new('d46_ribbon_tone','FLOAT','CURVE');attr.data.foreach_set('value',tone);old=o.material_slots[0].material;assert old and old.use_nodes and len(o.material_slots)==1 and o.material_slots[0].link=='DATA';mat=old.copy();mat.name=prefix+' | Coherent ribbon and support strand pigment';nt=mat.node_tree;hair=next(x for x in nt.nodes if x.bl_idname=='ShaderNodeBsdfHairPrincipled');assert hair.parametrization=='COLOR';a=next(x for x in nt.nodes if x.bl_idname=='ShaderNodeAttribute');assert a.attribute_name=='d34_lock_tone';a.attribute_name='d46_ribbon_tone';a.label='Rooted coherent highlight ribbon / support family'
    ramps=[x for x in nt.nodes if x.bl_idname=='ShaderNodeValToRGB'];body=next(x for x in ramps if len(x.color_ramp.elements)==3);root=next(x for x in ramps if len(x.color_ramp.elements)==4);body.color_ramp.elements[0].color=(*c['dark_shaft'],1);body.color_ramp.elements[1].color=(*c['mid_shaft'],1);body.color_ramp.elements[2].color=(*c['light_shaft'],1);root.color_ramp.elements[1].position=c['root_transition_start'];root.color_ramp.elements[2].position=c['root_transition_end'];rootmix=next(x for x in nt.nodes if x.bl_idname=='ShaderNodeMixRGB' and any(l.to_node==hair for l in x.outputs[0].links));rootmix.inputs[1].default_value=(*c['root_color'],1);hair.inputs['Roughness'].default_value=c['roughness'];hair.inputs['Radial Roughness'].default_value=c['radial_roughness'];mat.diffuse_color=(*c['mid_shaft'],1);d.materials[0]=mat;return mat.name

def apply_rail_groom(scene,prefix,config):
    c=cfg(config);choose(scene);get=lambda n:scene.objects[prefix+' | '+n];o=get(HAIR);D=o.data;assert D.users==1 and len(o.users_scene)==1 and not o.modifiers and not o.animation_data and o.parent is None and D.surface is None
    P,R,N,A=_read(o);roles=tuple(r for r in ROLES if prefix+' | '+r in scene.objects);assert SUPPORT in roles,'Rail authoring requires original two-carrier control';face=Carrier([get(FACE)]);support=Carrier([get(SUPPORT)]);skin=Carrier([get(r)for r in roles if r in ROLES[:5]]);eyes=Carrier([get(r)for r in roles if r in ROLES[5:]]);allc=Carrier([get(r)for r in roles]);goal,tone,front,outer,side=rails(P,face,support,c);Q=P.copy();factors=np.zeros(len(P));roots=[];lost=[];badroot=[];failed=[]
    oldlen=np.linalg.norm(np.diff(P.astype(float),axis=1),axis=2).sum(1);delta=goal-P
    for i,(p,r)in enumerate(zip(P,R)):
        if i%4000==0:print('D46_RAIL_CLEARANCE',i,len(P),flush=True)
        sg,*_=skin.sign(p[0]);roots.append(sg*1000)
        if sg>.0001 or sg<-.001:badroot.append(i)
        if not skin.hit(p[0],p[1]):lost.append(i)
        if eyes.hit(p[0],p[1])or not eyes.capsule(p[0],p[1],float(max(r[:2]))):failed.append((i,'root_eye'))
        for k in ((1.,.75,.50,.25,0.) if np.max(abs(delta[i]))>1e-9 else (0.,)):
            cand=(p+k*delta[i]).astype('<f4');newlen=np.linalg.norm(np.diff(cand.astype(float),axis=0),axis=1).sum();mx=float(np.max(np.linalg.norm(cand-p,axis=1))*1000)
            if not(c['min_arc_ratio']*oldlen[i]<=newlen<=c['max_arc_ratio']*oldlen[i])or mx>c['max_point_shift_mm']+.01:continue
            ax,cap=contacts(cand,r,allc)
            if not(ax or cap):Q[i]=cand;factors[i]=k;break
        else:failed.append((i,'no_clear_path'))
    print('D46_PHYSICAL',len(failed),len(badroot),len(lost),flush=True);assert np.array_equal(P[:,:3],Q[:,:3]);data=[];restore=np.zeros(len(P),bool)
    for az,el in c['rear_views']:
        B=frame(az,el);grid,depth,hit=projection(skin,P,B,c['fine_step'],margin=(c['max_point_shift_mm']*.001+.015));aa,vv,_=raster(P,R,B,grid,depth,hit);cc,ww,_=raster(Q,R,B,grid,depth,hit);rec,bad=compare(aa,vv,cc,ww,hit,c);data.append((az,el,B,grid,depth,hit,aa,vv,rec));print('D46_COVERAGE_INITIAL',az,el,rec,flush=True)
        if not rec['pass']:
            _,_,mark=raster(P,R,B,grid,depth,hit,bad);restore|=mark&(factors>0)
    if restore.any():Q[restore]=P[restore];factors[restore]=0
    first_restore=restore.copy();repair2=np.zeros(len(P),bool);after1=[]
    for az,el,B,grid,depth,hit,aa,vv,rec in data:
        if restore.any():cc,ww,_=raster(Q,R,B,grid,depth,hit);final,bad=compare(aa,vv,cc,ww,hit,c)
        else:final=rec;bad=np.zeros_like(hit)
        after1.append((final,bad));print('D46_COVERAGE_AFTER_FIRST',az,el,final,flush=True)
        if not final['pass']:
            _,_,mark=raster(P,R,B,grid,depth,hit,bad,watch_visible=True);repair2|=mark&(factors>0)
    if repair2.any():
        for i in np.flatnonzero(repair2):
            ax,cap=contacts(P[i],R[i],allc)
            if ax or cap:failed.append((int(i),'old_restored_contact',ax,cap))
        Q[repair2]=P[repair2];factors[repair2]=0;restore|=repair2
    print('D46_COVERAGE_REPAIR_COUNTS',int(first_restore.sum()),int(repair2.sum()),flush=True)
    reports=[]
    for (az,el,B,grid,depth,hit,aa,vv,rec),(before2,_) in zip(data,after1):
        if repair2.any():cc,ww,_=raster(Q,R,B,grid,depth,hit);final,_=compare(aa,vv,cc,ww,hit,c)
        else:final=before2
        reports.append({'view':[az,el],'initial':rec,'after_first_restore':before2,'final':final});print('D46_COVERAGE_FINAL',az,el,final,flush=True)
    changed=np.any(Q!=P,axis=(1,2));motion=np.linalg.norm(Q-P,axis=2)*1000;newlen=np.linalg.norm(np.diff(Q.astype(float),axis=1),axis=2).sum(1);ret=float(np.mean(factors[front]>=.50));med=float(np.median(np.max(motion[front,6:],1)));ratio=newlen/oldlen;goodstyle=ret>=c['min_front_retention'] and med>=c['min_front_median_motion_mm'];physical=not(failed or lost or badroot);cov=all(x['final']['pass']for x in reports);decision='PASS'if physical and cov and goodstyle else'HOLD'
    rec={'decision':decision,'physical_pass':physical,'coverage_pass':cov,'style_diagnostic_pass':bool(goodstyle),'count':len(P),'changed_curves':int(changed.sum()),'front_core_curves':int(front.sum()),'front_half_or_more_retained':ret,'front_median_max_motion_mm':med,'coverage_repair_restored':int(restore.sum()),'strength_counts':{str(x):int((factors==x).sum())for x in np.unique(factors)},'movement_max_mm':float(motion.max()),'arc_ratio':stats(ratio),'old_new_tip_z_mm':[stats(P[:,-1,2]*1000),stats(Q[:,-1,2]*1000)],'old_position_sha256':sha(P),'position_sha256':sha(Q),'radius_sha256':sha(R),'root_first3_exact':bool(np.array_equal(P[:,:3],Q[:,:3])),'coverage':reports,'root_signed_mm':stats(roots),'lost_first_exit':len(lost),'bad_roots':len(badroot),'axis_or_radius_failures':len(failed),'failure_examples':failed[:12],'carrier_mesh_hashes':allc.marks,'limits':'Static editable native control polylines, max-radius capsule; integer screen geometry coverage, not radiance, hair-hair, spline or dynamics; model-normalized rails and illustrative uncalibrated pigment.'}
    rec['coverage_repair1_count']=int(first_restore.sum());rec['coverage_repair2_count']=int(repair2.sum())
    print('D46_RAIL_RESULT',rec,flush=True)
    if decision!='PASS':return rec
    D.attributes['position'].data.foreach_set('vector',Q.reshape(-1,3).ravel());D.update_tag();rec['material']=shader(o,tone,prefix,c) if c['apply_material'] else o.material_slots[0].material.name
    q,r,n,a=_read(o);assert np.array_equal(q,Q)and np.array_equal(r,R)and np.array_equal(n,N)and all(np.array_equal(a[z],A[z])for z in A if z!='position');rec['tone_sha256']=sha(tone)if c['apply_material']else None;return rec


def apply_ribbon_material_only(scene,prefix,config):
 c=cfg(config);choose(scene);get=lambda n:scene.objects[prefix+' | '+n];o=get(HAIR);D=o.data;assert D.users==1 and len(o.users_scene)==1 and not o.modifiers and not o.animation_data and o.parent is None and D.surface is None
 P,R,N,A=_read(o);face=Carrier([get(FACE)]);support=Carrier([get(SUPPORT)]);_,tone,_,_,_=rails(P,face,support,c);mat=shader(o,tone,prefix,c);q,r,n,a=_read(o);assert np.array_equal(q,P)and np.array_equal(r,R)and np.array_equal(n,N)and all(np.array_equal(a[z],A[z])for z in A);assert set(a)==set(A)|{'d46_ribbon_tone'};return {'decision':'PASS','geometry_changed':False,'old_native_attrs_exact':True,'position_sha256':sha(P),'radius_sha256':sha(R),'tone_sha256':sha(tone),'material':mat,'limitation':'Native strand pigment, root-to-tip illustration only; no color calibration or hairstyle shape change.'}
