import numpy as np,bpy,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for role in ('day-3-3/groom','day-3-4/groom','day-3-9/groom'):sys.path.insert(0,str(ROOT/role))
from d39_brow_infill import _read,_guard
from d33_facial_groom import Surface,eye_names
from d34_layered_hair import Carrier,ROLES,FACE,choose
def _sha(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def _rotation(axis,deg):
 x,y,z=axis;K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]],float);a=np.deg2rad(deg)
 return np.eye(3)*np.cos(a)+K*np.sin(a)+np.outer(axis,axis)*(1-np.cos(a))
def _angles(P,sgn):
 q=P[:,-1]-P[:,1];return np.degrees(np.arctan2(q[:,2],sgn*q[:,0]))
def apply_brow_direction(scene,prefix,source_scene,source_prefix,config):
 assert scene!=source_scene and scene.name.startswith('26 |')
 choose(source_scene);src=Surface([source_scene.objects[source_prefix+' | '+FACE]])
 choose(scene);get=lambda n:scene.objects[prefix+' | '+n];o=get('Brows • strand groom');d=o.data
 oo=source_scene.objects[source_prefix+' | Brows • strand groom'];P,R,N,A=_read(o);P0,R0,N0,A0=_read(oo)
 assert len(o.users_scene)==1 and d.users==1 and len(d.materials)==1 and d.materials[0]==oo.data.materials[0]
 assert set(A)==set(A0) and all(np.array_equal(A[k],A0[k])for k in A)
 face=Surface([get(FACE)]);skin=Carrier([get(n)for n in ROLES[:5]]);eyes=Carrier([scene.objects[n]for s in 'RL'for n in eye_names(prefix,s)])
 idx=A['d33_attach_triangle'][:,0];assert np.array_equal(face.T,src.T) and np.array_equal(face.V[face.T[idx]],src.V[src.T[idx]])
 old=P.copy();bary=A['d33_attach_bary'];root=(face.V[face.T[idx]]*bary[:,:,None]).sum(1);t=A['d33_along'][:,0];side=A['d33_side'][:,0];sgn=np.where(side==1,1,-1);old_angle=_angles(P,sgn)
 maxdeg=float(config['max_angle_deg']);frac=float(config['section_fraction']);maxshift=float(config['max_tip_shift_mm'])*.001;safety=float(config.get('safety_mm',.02))*.001;eps=float(config.get('local_envelope_tolerance_mm',.04))*.001
 assert 0<maxdeg<=10 and .1<=frac<=.35 and maxshift<=.001
 edges=np.asarray(config.get('sections',[.1,.2,.3,.4,.5,.55]),float);assert edges[0]>=.1 and edges[-1]<=.65
 out=P.copy();changes=[];section_reports=[];skips={}
 for si in (0,1):
  allids=np.flatnonzero(side==si);extent=P[allids][:,:,[0,2]].reshape(-1,2);glo=extent.min(0);ghi=extent.max(0)
  for lo,hi in zip(edges[:-1],edges[1:]):
   ids=np.flatnonzero((side==si)&(t>=lo)&(t<hi));assert len(ids)>5
   a=old_angle[ids];center=float(np.median(a));lower=np.quantile(a,.45);zc=float(np.median(root[ids,2]));spread=float(np.ptp(root[ids,2]))
   elig=ids[(a<lower)&((root[ids,2]<=zc+.12*spread) | (t[ids]<.22))]
   order=elig[np.argsort(old_angle[elig],kind='stable')];want=int(round(len(ids)*frac));used=0;attempt=0
   for i in order:
    if used>=want:break
    attempt+=1
    xz=P[i][:,[0,2]]
    if np.any(xz<=glo+1e-5)or np.any(xz>=ghi-1e-5):skips['global_extremum']=skips.get('global_extremum',0)+1;continue
    nb=np.flatnonzero((side==si)&(abs(t-t[i])<=.065))
    loxo=P[nb][:,:,[0,2]].min(0)-eps;hixo=P[nb][:,:,[0,2]].max(0)+eps
    desired=min(maxdeg,max(0.,center-float(old_angle[i]))*.72);accepted=False
    if desired<2.:skips['already_directional']=skips.get('already_directional',0)+1;continue
    tri=face.V[face.T[idx[i]]];norm=np.cross(tri[1]-tri[0],tri[2]-tri[0]);norm/=np.linalg.norm(norm)
    if norm[1]>0:norm=-norm
    pivot=P[i,1].astype(float);rel=P[i,2:].astype(float)-pivot
    for scale in (1.,.75,.5):
     deg=desired*scale
     if deg<2.:continue
     rot=_rotation(norm,float(sgn[i])*deg);pp=P[i].copy();pp[2:]=(pivot+rel@rot.T).astype('<f4')
     assert np.array_equal(pp[:2],P[i,:2])
     shift=float(np.max(np.linalg.norm(pp-P[i],axis=1)))
     if shift>maxshift:continue
     q=pp[:,[0,2]]
     if np.any(q<loxo)or np.any(q>hixo)or np.any(q<glo)or np.any(q>ghi):continue
     ang=float(_angles(pp[None],sgn[i:i+1])[0]);delta=ang-float(old_angle[i])
     if delta<1.8 or delta>maxdeg+.25:continue
     g=_guard(pp,R[i],face,skin,eyes,safety)
     if g is None:continue
     out[i]=pp;used+=1;accepted=True;changes.append({'curve':int(i),'side':si,'section':[float(lo),float(hi)],'angle_before':float(old_angle[i]),'angle_after':ang,'angle_delta':delta,'rotation_deg':float(deg),'max_shift_mm':shift*1000,'min_skin_mm':g[0]*1000,'min_eye_mm':g[1]*1000});break
    if not accepted:skips['bounded_envelope_or_contact']=skips.get('bounded_envelope_or_contact',0)+1
   section_reports.append({'side':si,'section':[float(lo),float(hi)],'population':len(ids),'target':want,'eligible':len(elig),'attempted':attempt,'changed':used,'old_median_angle':center,'new_median_angle':float(np.median(_angles(out[ids],sgn[ids])))})
 moved=np.any(P!=out,axis=(1,2));assert len(out)==len(P) and np.array_equal(out[:,:2],P[:,:2]) and np.array_equal(out[(t<edges[0])|(t>=edges[-1])],P[(t<edges[0])|(t>=edges[-1])])
 L0=np.linalg.norm(np.diff(P.astype(float),axis=1),axis=2).sum(1);L1=np.linalg.norm(np.diff(out.astype(float),axis=1),axis=2).sum(1);maxerr=float(np.max(abs(L1-L0))*1000);assert maxerr<.0002
 env={}
 for si in (0,1):
  ii=side==si;a=P[ii][:,:,[0,2]].reshape(-1,2);b=out[ii][:,:,[0,2]].reshape(-1,2)
  env[str(si)]={'old_new_min_delta_mm':((b.min(0)-a.min(0))*1000).tolist(),'old_new_max_delta_mm':((b.max(0)-a.max(0))*1000).tolist()}
  assert np.array_equal(a.min(0),b.min(0))and np.array_equal(a.max(0),b.max(0))
 if min(np.bincount(side[moved],minlength=2))<int(config.get('min_changes_per_side',30)):
  return {'decision':'HOLD','reason':'Too few physically safe directional candidates','sections':section_reports,'skips':skips}
 d.attributes['position'].data.foreach_set('vector',out.reshape(-1,3).ravel());bpy.context.view_layer.update()
 P2,R2,N2,A2=_read(o);assert np.array_equal(P2,out)and all(np.array_equal(A2[k],A[k])for k in A if k!='position')and np.array_equal(N2,N)
 return {'decision':'GENERATION_TECH_PASS','count':len(P2),'changed_curves':int(moved.sum()),'changed_by_side':np.bincount(side[moved],minlength=2).tolist(),'unchanged_curves':int((~moved).sum()),'all_roots_and_first_exit_control_exact':True,'outer_tail_and_inner_start_exact':True,'length_error_model_mm_max':maxerr,'global_projected_envelope_exact':True,'envelope':env,'actual_angle_delta_range_deg':[float(min(c['angle_delta']for c in changes)),float(max(c['angle_delta']for c in changes))],'angle_delta_median_deg':float(np.median([c['angle_delta']for c in changes])),'max_point_move_model_mm':float(max(c['max_shift_mm']for c in changes)),'min_changed_sampled_skin_margin_model_mm':float(min(c['min_skin_mm']for c in changes)),'min_changed_sampled_eye_margin_model_mm':float(min(c['min_eye_mm']for c in changes)),'position_sha256':_sha(P2),'radius_sha256':_sha(R2),'sections':section_reports,'skips':skips,'changes':changes,'method':'Native low-angle lower/medial-interior selection from local model distribution; proper rigid tangent-plane rotation around fixed first-exit control, bounded local/global projected envelope and adaptive skin/eye radius plus safety. No count/color/root/tail or material edit.'}
def apply_brows(scene,prefix,config):
 source=next(s for s in bpy.data.scenes if s.name.startswith('25 |'))
 return apply_brow_direction(scene,prefix,source,'D39',config)
