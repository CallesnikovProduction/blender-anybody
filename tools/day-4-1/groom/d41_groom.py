"""Separate static guide-return and physically based hair-fiber material studies.

Existing editable Curves, no personal source data, no images or animation.
A rotates inherited segment vectors through a coherent return arc; B changes
only the scalp material graph, leaving all positions/radii/contact data intact.
"""
from __future__ import annotations
import hashlib
import json
import math
import sys
from pathlib import Path
import bpy
import numpy as np

for parent in Path(__file__).resolve().parents:
    for candidate in (parent/'tools', parent/'repo'/'tools'):
        if (candidate/'day-3-4/groom/d34_layered_hair.py').is_file():
            for rel in ('day-3-3/groom','day-3-4/groom','day-3-9/groom'):
                sys.path.insert(0,str(candidate/rel))
            break
    else:
        continue
    break
from d34_layered_hair import Carrier, ROLES, FACE, SUPPORT, HAIR, choose, contacts, sha, smooth, stats
from d39_brow_infill import _read

def settings(config):
    return json.loads(Path(config).read_text()) if isinstance(config,(str,Path)) else dict(config)

def protected(scene,prefix):
    choose(scene)
    o=scene.objects[prefix+' | '+HAIR]
    if o.type!='CURVES' or len(o.users_scene)!=1 or o.data.users!=1 or o.modifiers or o.animation_data:
        raise ValueError('Isolated, native editable static scalp copy required')
    if len(o.data.materials)!=1:
        raise ValueError('Expected exactly one assigned scalp material')
    return o

def return_design(P,flow,face,support,config):
    if flow.shape!=P.shape:
        raise ValueError('A model with stable inherited curve indices is required')
    q=P.astype(np.float64);f=flow.astype(np.float64);K=P.shape[1];W=face.hi[0]-face.lo[0]
    xc=.5*(face.lo[0]+face.hi[0]);yc=.5*(face.lo[1]+support.hi[1])
    root=f[:,0];h=(root[:,2]-root[:,2].min())/np.ptp(root[:,2]);mid=f[:,K//2]
    phi=np.arctan2(mid[:,0]-xc,-(mid[:,1]-yc));front=smooth((np.cos(phi)+.15)/.78)
    side=np.sign(mid[:,0]-xc);num=int(config['flow_sections'])
    phase=(phi+np.pi)/(2*np.pi)*num+.52*(h-.5)+.13*np.sin(3*phi+.6)
    ids=np.floor(phase).astype(int)%num;sub=phase-np.floor(phase)
    scores=[]
    for g in np.unique(ids):
        I=np.flatnonzero(ids==g)
        if len(I)<len(P)*.012 or float(np.mean(side[I]))*config['style_side']<.9:continue
        fr=float(np.mean(front[I]))
        if fr<config['min_family_frontness']:continue
        scores.append((len(I)*fr**2,int(g),I))
    if not scores:raise ValueError('No coherent front-side family')
    _,g,I=max(scores,key=lambda v:(v[0],-v[1]))
    ph=float(np.angle(np.mean(np.exp(1j*phi[I]))))
    radial=np.array([np.sin(ph),-np.cos(ph),0.])
    tangent=np.array([np.cos(ph),np.sin(ph),0.])
    start=K-1-int(config['tail_segments'])
    assert start>=K-8 and start>2
    # Guide-group centre has a full return. Neighboring members curl with
    # bounded correlated variation, preserving each intrinsic segment length.
    softness=smooth(np.minimum(sub[I],1-sub[I])/.18)
    angular=(config['turn_min_deg']+(config['turn_max_deg']-config['turn_min_deg'])*softness)
    angular*=.90+.10*smooth((h[I]-.15)/.75)
    theta=angular*np.pi/180.
    out=q.copy()
    for j in range(start+1,K):
        dv=q[I,j]-q[I,j-1];rr=dv@radial;zz=dv[:,2]
        u=(j-start)/(K-1-start)
        turn=theta*smooth(u)
        newr=rr*np.cos(turn)-zz*np.sin(turn)
        newz=rr*np.sin(turn)+zz*np.cos(turn)
        out[I,j]=out[I,j-1]+dv+(newr-rr)[:,None]*radial
        out[I,j,2]+=newz-zz
    return out, I, g, radial, start, angular

def _replay_tail(p,radial,start,angle,strength):
    q=p.astype(np.float64);out=q.copy();K=len(q)
    for j in range(start+1,K):
        d=q[j]-q[j-1];rr=d@radial;zz=d[2]
        turn=angle*np.pi/180.*strength*smooth((j-start)/(K-1-start))
        nr=rr*np.cos(turn)-zz*np.sin(turn);nz=rr*np.sin(turn)+zz*np.cos(turn)
        out[j]=out[j-1]+d+(nr-rr)*radial;out[j,2]+=nz-zz
    return out.astype('<f4')

def apply_return_curl(scene,prefix='D41',config=None):
    cfg=settings(config);o=protected(scene,prefix);d=o.data
    get=lambda n:scene.objects[prefix+' | '+n]
    P,R,N,A=_read(o)
    src=next(s for s in bpy.data.scenes if s.name.startswith(f"{cfg['flow_scene_index']:02d} |"))
    flow,fr,fn,fa=_read(src.objects[cfg['flow_prefix']+' | '+HAIR])
    assert np.array_equal(N,fn) and np.array_equal(R,fr)
    assert np.array_equal(A['d33_attach_triangle'],fa['d33_attach_triangle'])
    assert np.array_equal(A['d33_attach_owner'],fa['d33_attach_owner'])
    face=Carrier([get(FACE)]);support=Carrier([get(SUPPORT)])
    skin=Carrier([get(FACE),get(SUPPORT)]);all_surface=Carrier([get(x)for x in ROLES])
    proposal,I,g,radial,start,angles=return_design(P,flow,face,support,cfg)
    is_target=np.zeros(len(P),bool);is_target[I]=True
    indexed={int(i):k for k,i in enumerate(I)}
    Q=P.copy();roots=[];exit_lost=[];failed=[];strength=[]
    for i in range(len(P)):
        if i%4000==0:print('D41_RETURN_CLEARANCE',i,len(P),flush=True)
        sg,dist,_,_,_=skin.sign(P[i,0]);roots.append(sg*1000)
        if not skin.hit(P[i,0],P[i,1]):exit_lost.append(i)
        if is_target[i]:
            # A failed full curve may be shortened in turn (proper rotations
            # preserve length), not moved off its native attachment or repaired
            # with arbitrary point shifts. Only this family may change.
            for k in (1.,.8,.6,.4,.2,0.):
                cand=(proposal[i].astype('<f4') if k==1 else _replay_tail(P[i],radial,start,angles[indexed[i]],k))
                a,b=contacts(cand,R[i],all_surface)
                if not(a or b):
                    Q[i]=cand;strength.append(k);break
            else:
                failed.append([i,a,b]);strength.append(-1.)
        else:
            a,b=contacts(P[i],R[i],all_surface)
            if a or b:failed.append([i,a,b])
    roots=np.asarray(roots);st=np.asarray(strength)
    assert np.array_equal(P[:,:start+1],Q[:,:start+1])
    assert np.array_equal(P[~is_target],Q[~is_target])
    oldlen=np.linalg.norm(np.diff(P.astype(float),axis=1),axis=2).sum(1)
    newlen=np.linalg.norm(np.diff(Q.astype(float),axis=1),axis=2).sum(1)
    oldtail=P[I,-1]-P[I,-2];newtail=Q[I,-1]-Q[I,-2]
    # Distal upward turning and actual inward-return (negative radial tangent)
    # are diagnostics, not proxy likeness. All physical constraints strict.
    oldup=float(np.mean(oldtail[:,2]>0));newup=float(np.mean(newtail[:,2]>0))
    oldreturn=float(np.mean(oldtail@radial<0));newreturn=float(np.mean(newtail@radial<0))
    root_bad=int(np.count_nonzero((roots>.10)|(roots<-1.)))
    decision='PASS' if not(failed or exit_lost or root_bad) and (st>=.6).mean()>=.95 and newup>=.7 and newreturn>=.35 and np.max(abs(oldlen-newlen))*1000<.001 else 'HOLD'
    report={'decision':decision,'curve_count':len(P),'selected_family':int(g),'selected_count':len(I),'changed_curves':int(np.any(Q!=P,axis=(1,2)).sum()),'anchor_control':int(start),'first_controls_exact':True,'all_unchanged_family_exact':True,'max_length_delta_mm':float(np.max(abs(oldlen-newlen))*1000),'max_point_shift_mm':float(np.max(np.linalg.norm(Q-P,axis=2))*1000),'tail_upward_old_new':[oldup,newup],'tail_radially_returning_old_new':[oldreturn,newreturn],'tail_tip_z_mm_old_new':[stats(P[I,-1,2]*1000),stats(Q[I,-1,2]*1000)],'local_strength_counts':{str(k):int((st==k).sum())for k in np.unique(st)},'root_signed_mm':stats(roots),'float_or_buried_roots':root_bad,'missing_first_exit_count':len(exit_lost),'axis_failed_count':sum(len(x[1])for x in failed),'capsule_failed_count':sum(len(x[2])for x in failed),'failure_examples':failed[:12],'carrier_mesh_hashes':all_surface.marks,'position_old_sha256':sha(P),'position_sha256':sha(Q),'radius_sha256':sha(R),'root_first_exit_sha256':sha(Q[:,:2]),'old_material':d.materials[0].name}
    print('D41_RETURN_CURL',report,flush=True)
    if decision!='PASS':return report
    d.attributes['position'].data.foreach_set('vector',Q.reshape(-1,3).ravel());d.update_tag()
    P2,R2,N2,A2=_read(o)
    assert np.array_equal(P2,Q) and np.array_equal(R2,R) and np.array_equal(N2,N) and all(np.array_equal(A2[k],A[k])for k in A if k!='position')
    return report

def _node(nt,kind,label,x,y):
    n=nt.nodes.new(kind);n.label=label;n.location=(x,y);return n

def _math(nt,op,a,b,label,x,y):
    n=_node(nt,'ShaderNodeMath',label,x,y);n.operation=op
    for i,v in enumerate((a,b)):
        if isinstance(v,(int,float)):n.inputs[i].default_value=float(v)
        else:nt.links.new(v,n.inputs[i])
    return n.outputs[0]

def _ramp(nt,v,points,label,x,y):
    n=_node(nt,'ShaderNodeValToRGB',label,x,y);cr=n.color_ramp;cr.interpolation='EASE'
    es=[cr.elements[0],cr.elements[-1]]
    for i,(p,c) in enumerate(points):
        e=es[i] if i<2 else cr.elements.new(float(p))
        e.position=float(p);e.color=(float(c),)*3+(1.,)
    nt.links.new(v,n.inputs[0]);return n.outputs['Color']

def _mix(nt,a,b,f,label,x,y):
    # Scalar lerp via math avoids opaque socket indexing.
    s=_math(nt,'SUBTRACT',b,a,label+' difference',x,y)
    t=_math(nt,'MULTIPLY',f,s,label+' weighted',x+145,y)
    return _math(nt,'ADD',a,t,label,x+290,y)

def _map(nt,v,lo,hi,label,x,y):
    n=_node(nt,'ShaderNodeMapRange',label,x,y);n.clamp=True
    n.inputs['From Min'].default_value=0.;n.inputs['From Max'].default_value=1.
    n.inputs['To Min'].default_value=float(lo);n.inputs['To Max'].default_value=float(hi)
    nt.links.new(v,n.inputs['Value']);return n.outputs['Result']

def apply_fiber_material(scene,prefix='D41',config=None):
    cfg=settings(config);o=protected(scene,prefix);d=o.data
    P,R,N,A=_read(o);assert 'd34_lock_tone' in A
    old=d.materials[0];mat=bpy.data.materials.new(prefix+' | Melanin layered fiber absorption')
    mat.use_nodes=True;nt=mat.node_tree;nt.nodes.clear()
    hair=_node(nt,'ShaderNodeBsdfHairPrincipled','Physical hair fiber absorption and lobe scattering',1130,220)
    hair.parametrization='MELANIN'
    h=hair.inputs
    for name in ('Melanin','Melanin Redness','Tint','Roughness','Radial Roughness','IOR','Coat','Offset'):
        assert name in h and h[name].enabled, f'Unsupported native hair input: {name}'
    a=_node(nt,'ShaderNodeAttribute','Inherited coherent lock family',-1250,450);a.attribute_name='d34_lock_tone'
    info=_node(nt,'ShaderNodeHairInfo','Native strand length and independent variation',-1250,70)
    blend=float(cfg['fine_tone_variation'])
    family=_mix(nt,a.outputs['Fac'],info.outputs['Random'],blend,'Coherent majority + small per-strand variation',-1070,450)
    root=_map(nt,family,*cfg['root_melanin'],'Dark pigment at scalp root',-570,665)
    shaft=_ramp(nt,family,cfg['shaft_melanin_ramp'],'Dark body and distinct lightened ribbons',-570,365)
    transition=_ramp(nt,info.outputs['Intercept'],cfg['root_transition'],'Grow-out-to-lightened transition',-570,35)
    melanin=_mix(nt,root,shaft,transition,'Root to mature shaft absorption',-220,470)
    redness=_map(nt,family,*cfg['melanin_redness'],'Muted hue variation; not source-calibrated',-570,-230)
    # Roughness is a physically motivated property, not an encoded image
    # highlight. Mature lightened shafts scatter more broadly than roots.
    rr=_map(nt,family,*cfg['shaft_roughness'],'Fiber-family longitudinal roughness',-570,-530)
    rad=_map(nt,info.outputs['Random'],*cfg['radial_roughness'],'Fine radial scattering variation',-570,-840)
    rough=_mix(nt,float(cfg['root_roughness']),rr,transition,'Rougher shaft than root',-220,-530)
    offset=_map(nt,info.outputs['Random'],*cfg['offset_rad'],'Small native cuticle tilt variation',-220,-865)
    for n,v in [('Melanin',melanin),('Melanin Redness',redness),('Roughness',rough),('Radial Roughness',rad),('Offset',offset)]:
        nt.links.new(v,h[n])
    h['Tint'].default_value=(*cfg['tint'],1.)
    h['IOR'].default_value=float(cfg['ior']);h['Coat'].default_value=float(cfg['coat'])
    h['Random Color'].default_value=0.;h['Random Roughness'].default_value=0.
    out=_node(nt,'ShaderNodeOutputMaterial','Actual shader output',1380,220);nt.links.new(hair.outputs[0],out.inputs['Surface'])
    mat.diffuse_color=tuple(cfg['viewport_color'])+(1.,)
    assert d.materials[0]==old;d.materials[0]=mat;d.update_tag()
    P2,R2,N2,A2=_read(o)
    assert np.array_equal(P,P2)and np.array_equal(R,R2)and np.array_equal(N,N2)and all(np.array_equal(A2[k],A[k])for k in A)
    rec={'decision':'PASS','position_sha256':sha(P),'radius_sha256':sha(R),'whole_geometry_and_all_attrs_exact':True,'old_material':old.name,'new_material':mat.name,'native_parametrization':hair.parametrization,'native_linked_inputs':[n for n in ('Melanin','Melanin Redness','Roughness','Radial Roughness','Offset')if h[n].is_linked],'family_tone_quantiles':stats(A['d34_lock_tone'][:,0]),'external_images':0}
    print('D41_LIVING_FIBER_MATERIAL',rec,flush=True)
    return rec
