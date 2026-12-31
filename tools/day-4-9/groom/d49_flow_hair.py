"""Static non-contracting front flow, new motion along existing rooted native fibres.
A geometric, length-preserving component and separately attributable native root/shaft
pigment. All numerical style configuration and replay payloads remain private.
This is not anatomical inference or hair dynamics.
"""
from __future__ import annotations
import json,sys,hashlib
from pathlib import Path
import bpy,numpy as np
for p in Path(__file__).resolve().parents:
    for r in (p/'repo/tools',p/'tools'):
        if (r/'day-4-6/groom/d46_rail_groom.py').is_file():break
    else:continue
    break
else:raise RuntimeError('missing native helpers')
for s in ('day-4-4/groom','day-4-5/groom','day-4-6/groom','day-4-8/groom','day-3-4/groom','day-3-9/groom','day-3-3/groom','day-3-2/groom'):sys.path.insert(0,str(r/s))
from d34_layered_hair import Carrier,ROLES,FACE,choose,contacts,smooth,stats,sha
from d39_brow_infill import _read
from d44_coherent_bundles import limit_length
from d46_rail_groom import interp,raster,compare
from d45_hierarchical_groom import projection
from d48_facial_flow import opacity_context,coverage
from d32_aperture_groom_probe import frame
HAIR='Scalp • strand groom'
def cfg(c):return json.loads(Path(c).read_text())if isinstance(c,(str,Path))else dict(c)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def native(scene,prefix):
    choose(scene);get=lambda k:scene.objects[prefix+' | '+k];o=get(HAIR);D=o.data
    assert D.users==1 and len(o.users_scene)==1 and o.parent is None and not o.modifiers and not o.animation_data and D.surface is None
    P,R,N,A=_read(o);return o,P,R,N,A
def flow_field(P,A,c):
    """Use only the actual rooted cloud, not full bust bounding box or a photo fit.
    Continuous, noncontracting coherent offsets per overlapping front family.
    A smooth segment-length solve follows each original fibre individually;
    no guide-centre attraction, replacement root or uniform bundle contraction."""
    p=P.astype(float);r=p[:,0];K=P.shape[1];t=np.linspace(0,1,K)
    W=float(np.ptp(r[:,0]));xc=float(np.median(r[:,0]));yc=float(.5*(np.quantile(r[:,1],.10)+np.quantile(r[:,1],.90)));h=(r[:,2]-r[:,2].min())/np.ptp(r[:,2])
    J=int(round(c['front_station']*(K-1)));mid=p[:,J]
    front=smooth((yc-c['front_boundary_width']*W-mid[:,1])/(W*c['front_transition_width']))
    side=np.where(mid[:,0]>=xc,1.,-1.);favor=np.where(side==c['dominant_side'],1.,c['opposed_scale'])
    # Overlapping near-face / underlock families, assigned by actual native
    # anterior root position and elevation, not clusters contracted to a rail.
    front_root=1-smooth((r[:,1]-np.quantile(r[:,1],.09))/(W*c['family_depth_width']))
    high=smooth((h-c['high_start'])/c['high_width'])
    lead=np.clip(.15+.65*front_root+.20*high,0,1)
    f=smooth((lead-.22)/.57)
    w=front*(.40+.60*high)
    crown=w*high*(.25+.75*f)*favor
    arch=smooth((t-c['crown_start'])/c['crown_rise'])*(1-smooth((t-c['crown_end'])/c['crown_ease']))
    drift=smooth((t-.18)/.12)*(1-smooth((t-.34)/.15))
    T=p.copy()
    T[:,:,0]+=side[:,None]*W*crown[:,None]*(c['crown_inward']*arch[None,:]+c['crown_side_return']*drift[None,:])
    T[:,:,1]+=W*crown[:,None]*c['crown_anterior']*arch[None,:]
    T[:,:,2]+=W*crown[:,None]*c['crown_lift']*arch[None,:]
    # Two distinct continuous long waves, each individual retains its old
    # cross-sectional spacing. The lower curl begins at a different arc
    # station for the underlayer. This yields a returning sweep without ropes.
    u=np.asarray(c['wave_stations'],float)
    v0=interp(u,np.asarray(c['lead_wave'],float),t)
    v1=interp(u,np.asarray(c['under_wave'],float),t)
    field=f[:,None,None]*v0[None,:,:]+(1-f)[:,None,None]*v1[None,:,:]
    envelope=smooth((t-c['wave_start'])/c['wave_ramp'])
    # Continuous local phase modulation through a small smooth transverse
    # roll. Different root-relative heights remain layered, no random noise.
    phase=2.1*np.arctan2(side*(r[:,0]-xc),-(r[:,1]-yc))+2.6*h
    spread=.70+.30*np.cos(phase)
    wave=w*(.78+.22*f)*(.80+.20*favor)
    D=field*(W*wave*spread)[:,None,None]*envelope[None,:,None]
    D[:,:,0]*=side[:,None]
    # Keep gaze area exposed. A proximal crown sweep may pass in front of
    # forehead, but no inward displacement of the actual eye-height side band.
    eyeband=smooth((p[:,:,2]-np.quantile(r[:,2],.06))/(W*.12))*(1-smooth((p[:,:,2]-np.quantile(r[:,2],.28))/(W*.09)))
    D[:,:,0]+=side[:,None]*np.maximum(0,-side[:,None]*D[:,:,0])*eyeband
    T+=D;T[:,:3]=p[:,:3]
    cap=np.linalg.norm(T-p,axis=2).max(1);T=p+(T-p)*np.minimum(1,c['max_motion_mm']*.001/np.maximum(cap,1e-14))[:,None,None];T[:,:3]=p[:,:3]
    Q=limit_length(P,T,c['max_turn_deg']);Q[front<=0]=P[front<=0]
    # A COW pigment mask uses the same native root family, with a coherent
    # principal ribbon and darker underlying shafts. Preserve posterior tone
    # attributes and color family; the actual optical graph is separate.
    old=A['d34_lock_tone'][:,0].astype(float)
    band=np.exp(-((f-c['tone_band_center'])/c['tone_band_width'])**2)
    secondary=np.exp(-((f-c['tone_secondary_center'])/c['tone_secondary_width'])**2)
    new=np.clip(c['tone_base']+c['tone_main']*band+c['tone_secondary']*secondary+.06*np.cos(phase),.06,.96)
    alpha=front*c['tone_mix'];tone=(old*(1-alpha)+new*alpha).astype('<f4')
    return Q,T,tone,{'front':front,'lead':f,'crown':crown,'side':side,'root_width_mm':W*1000}
def native_marks(scene,prefix):
    choose(scene);get=lambda k:scene.objects[prefix+' | '+k];roles=tuple(k for k in ROLES if prefix+' | '+k in scene.objects)
    return Carrier([get(k)for k in roles if k in ROLES[:5]]),Carrier([get(k)for k in roles if k in ROLES[5:]]),Carrier([get(k)for k in roles]),roles
def apply_flow_geometry(scene,prefix,config_data):
    c=cfg(config_data);o,P,R,N,A=native(scene,prefix);S,E,X,roles=native_marks(scene,prefix);proposal,target,tone,aux=flow_field(P,A,c)
    original_len=np.linalg.norm(np.diff(P.astype(float),axis=1),axis=2).sum(1);Q=P.copy();factors=np.zeros(len(P));root=[];lost=[];badroot=[];fail=[]
    # Full actual axis/capsule proof, even unchanged veil, after exact seating.
    for i,(p,r)in enumerate(zip(P,R)):
        if i%4000==0:print('D49_CLEARANCE',i,len(P),flush=True)
        s,*_=S.sign(p[0]);root.append(s*1000)
        if not -.001<=s<=.0001:badroot.append(i)
        if not S.hit(p[0],p[1]):lost.append(i)
        if E.hit(p[0],p[1]) or not E.capsule(p[0],p[1],float(max(r[:2]))):fail.append((i,'root_eye'))
        opts=(1.,.75,.50,.25,0.) if np.any(proposal[i]!=p)else(0.,)
        for strength in opts:
            cand=proposal[i]if strength==1 else p if strength==0 else limit_length(p[None],p[None].astype(float)+strength*(target[i:i+1]-p[None]),c['max_turn_deg'])[0]
            maxd=float(np.max(np.linalg.norm(cand-p,axis=1))*1000);arc=float(np.linalg.norm(np.diff(cand.astype(float),axis=0),axis=1).sum())
            if maxd>c['max_motion_mm']+.0002 or abs(arc-original_len[i])>.000001:continue
            ax,cap=contacts(cand,r,X)
            if not(ax or cap):Q[i]=cand;factors[i]=strength;break
        else:fail.append((i,'no_native_path'))
    assert np.array_equal(Q[:,:3],P[:,:3]);print('D49_PHYSICAL',len(fail),len(badroot),len(lost),flush=True)
    # Strict prior rear ray/cell gate; exactly one causal restore only for old
    # visible fibres actually supplying lost cells, both frozen views together.
    reports=[];data=[];restore=np.zeros(len(P),bool)
    for az,el in c['rear_views']:
        B=frame(az,el);grid,depth,hit=projection(S,P,B,c['fine_step'],margin=(c['max_motion_mm']*.001+.015))
        aa,vv,_=raster(P,R,B,grid,depth,hit);cc,ww,_=raster(Q,R,B,grid,depth,hit);rec,bad=compare(aa,vv,cc,ww,hit,c);data.append((az,el,B,grid,depth,hit,aa,vv,rec));print('D49_REAR_INITIAL',az,el,rec,flush=True)
        if not rec['pass']:
            _,_,mark=raster(P,R,B,grid,depth,hit,bad,watch_visible=True);restore|=mark&(factors>0)
    if restore.any():
        for i in np.flatnonzero(restore):
            ax,cap=contacts(P[i],R[i],X)
            if ax or cap:fail.append((int(i),'restored',ax,cap))
        Q[restore]=P[restore];factors[restore]=0
    for az,el,B,grid,depth,hit,aa,vv,rec in data:
        if restore.any():cc,ww,_=raster(Q,R,B,grid,depth,hit);final,_=compare(aa,vv,cc,ww,hit,c)
        else:final=rec
        reports.append({'view':[az,el],'initial':rec,'final':final});print('D49_REAR_FINAL',az,el,final,flush=True)
    # Optics uses actual S36 active opaque shell exteriors and fixed ten views.
    # No new scalp-covered aperture allowed, including peripheral.
    context=opacity_context(scene,prefix);opaque=[]
    for az,el,side,B,g,m,d in context:
        vis=m>0;ip=m>=2;pup=m==3
        _,old,_=coverage((P,R),B,g,d,d,vis,vis);_,new,_=coverage((Q,R),B,g,d,d,vis,vis)
        rr={'view':[az,el,side],'old_new_ap':[int((old&vis).sum()),int((new&vis).sum())],'added_ap':int((new&~old&vis).sum()),'added_IP':int((new&~old&ip).sum()),'new_pupil':int((new&pup).sum())};rr['pass']=not(rr['added_ap']or rr['added_IP']or rr['new_pupil']);opaque.append(rr);print('D49_SCALP_OPAQUE',rr,flush=True)
    moved=np.linalg.norm(Q-P,axis=2)*1000;length=np.linalg.norm(np.diff(Q.astype(float),axis=1),axis=2).sum(1);maxerr=float(abs(length-original_len).max()*1000)
    primary=aux['front']>.70;lead=primary&(aux['lead']>.65);active=float(np.mean(factors[primary]>=.5));med=float(np.median(moved[primary].max(1)));lead_med=float(np.median(moved[lead].max(1)));rear=aux['front']<=0
    goodstyle=active>=c['min_front_retention'] and med>=c['min_front_median_motion_mm'] and lead_med>=c['min_lead_median_motion_mm']and maxerr<.001 and moved.max()<=c['max_motion_mm']+.0002
    physical=not(fail or badroot or lost);cov=all(x['final']['pass']for x in reports);opt=all(x['pass']for x in opaque);decision='PASS'if physical and cov and opt and goodstyle else'HOLD'
    V={'decision':decision,'physical_pass':physical,'coverage_pass':cov,'opacity_pass':opt,'style_diagnostic_pass':bool(goodstyle),'count':len(P),'native_root_width_mm':aux['root_width_mm'],'changed_curves':int(np.any(Q!=P,axis=(1,2)).sum()),'rear_exact_curves':int(rear.sum()),'primary_curves':int(primary.sum()),'lead_curves':int(lead.sum()),'front_half_or_more_retained':active,'front_median_max_motion_mm':med,'lead_median_max_motion_mm':lead_med,'max_motion_mm':float(moved.max()),'arc_error_mm':maxerr,'coverage_repair_restored':int(restore.sum()),'strength_counts':{str(x):int((factors==x).sum())for x in np.unique(factors)},'old_position_sha256':sha(P),'position_sha256':sha(Q),'radius_sha256':sha(R),'tone_sha256':sha(tone),'root_first3_exact':bool(np.array_equal(Q[:,:3],P[:,:3])),'root_signed_mm':stats(root),'lost_first_exit':len(lost),'bad_roots':len(badroot),'axis_or_radius_failures':len(fail),'failure_examples':fail[:12],'coverage':reports,'opacity':opaque,'carrier_mesh_hashes':X.marks,'limits':'Native static control polylines, no dynamics, hair-hair, or exact rendered-spline proof. Max sampled endpoint radius, direct opaque ray/cell coverage and all skin/eye exterior collision; uncalibrated illustrative pigmentation.'}
    print('D49_FLOW_RESULT',V,flush=True)
    if decision!='PASS':return V,None
    d=o.data;d.attributes['position'].data.foreach_set('vector',Q.reshape(-1,3).ravel());d.update_tag();p,r,n,a=_read(o)
    assert np.array_equal(p,Q)and np.array_equal(r,R)and np.array_equal(n,N)and all(np.array_equal(a[k],A[k])for k in A if k!='position')and np.array_equal(P[rear],Q[rear])
    return V,tone

def apply_flow_material(scene,prefix,config_data,tone):
    """Same exact selected hairstyle native arrays, one private COW hair material."""
    c=cfg(config_data);o,P,R,N,A=native(scene,prefix);D=o.data;assert D.attributes.get('d49_flow_tone') is None
    t=np.asarray(tone,dtype='<f4').reshape(-1);assert len(t)==len(P);x=D.attributes.new('d49_flow_tone','FLOAT','CURVE');x.data.foreach_set('value',t)
    old=o.material_slots[0].material;assert old and old.use_nodes and len(o.material_slots)==1 and o.material_slots[0].link=='DATA'
    mat=old.copy();mat.name=prefix+' | Dimensional root-to-ribbon hair';tree=mat.node_tree
    hair=next(n for n in tree.nodes if n.bl_idname=='ShaderNodeBsdfHairPrincipled');assert hair.parametrization=='COLOR'
    attr=next(n for n in tree.nodes if n.bl_idname=='ShaderNodeAttribute');assert attr.attribute_name=='d34_lock_tone';attr.attribute_name='d49_flow_tone';attr.label='Continuous native lead-and-underlock tonal families'
    ramps=[n for n in tree.nodes if n.bl_idname=='ShaderNodeValToRGB'];body=next(n for n in ramps if len(n.color_ramp.elements)==3);root=next(n for n in ramps if len(n.color_ramp.elements)==4)
    for el,col in zip(body.color_ramp.elements,c['shaft_colors']):el.color=(*col,1.)
    root.color_ramp.elements[1].position=c['dark_root_hold'];root.color_ramp.elements[2].position=c['root_transition_end']
    mix=next(n for n in tree.nodes if n.bl_idname=='ShaderNodeMixRGB'and any(l.to_node==hair for l in n.outputs[0].links));old_root=tuple(mix.inputs[1].default_value);mix.inputs[1].default_value=(*c['root_tone'],1.)
    hair.inputs['Roughness'].default_value=c['roughness'];hair.inputs['Radial Roughness'].default_value=c['radial_roughness']
    mat.diffuse_color=(*c['shaft_colors'][1],1.);D.materials[0]=mat
    q,r,n,b=_read(o);assert np.array_equal(q,P)and np.array_equal(r,R)and np.array_equal(n,N)and all(np.array_equal(b[k],A[k])for k in A)and set(b)==set(A)|{'d49_flow_tone'}and np.array_equal(b['d49_flow_tone'][:,0],t)
    return {'decision':'PASS','positions_sha256':sha(q),'radii_sha256':sha(r),'tone_sha256':sha(t),'old_material':old.name,'new_material':mat.name,'old_root':old_root,'geometry_unchanged':True,'limits':'Illustrative native pigment and directional hair scattering; color not calibrated from photography.'}
