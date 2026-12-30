from __future__ import annotations
import numpy as np,bpy,hashlib,sys
from pathlib import Path
from mathutils import Vector
for p in Path(__file__).resolve().parents:
    if (p/'day-3-3/groom/d33_facial_groom.py').is_file():
        sys.path.insert(0,str(p/'day-3-3/groom'));sys.path.insert(0,str(p/'day-3-4/groom'));break
from d33_facial_groom import Surface,eye_names
from d34_layered_hair import Carrier,ROLES,FACE,choose
from d39_brow_infill import _read

def _sha(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def _normal(tri):
 n=np.cross(tri[1]-tri[0],tri[2]-tri[0]);n/=np.linalg.norm(n)
 return n if n[1]<=0 else -n
def _rotation(old,new):
 a=old-old.mean(0);b=new-new.mean(0);u,s,vt=np.linalg.svd(a.T@b)
 r=vt.T@u.T
 if np.linalg.det(r)<0:vt[-1]*=-1;r=vt.T@u.T
 assert np.linalg.det(r)>.999999 and float((_normal(old)@r.T)@_normal(new))>.99999
 return r
def _surfaces(s,p):
 choose(s);get=lambda n:s.objects[p+' | '+n]
 return Surface([get(FACE)]),Carrier([get(n)for n in ROLES[:5]]),Carrier([s.objects[n]for side in 'RL'for n in eye_names(p,side)])
def _probe(P,R,F,S,E):
 roots=[];lost=[];axis=set();cap=set();margin={};skinmin=1.;eyemin=1.
 for i,(p,r)in enumerate(zip(P,R)):
  q=[Vector(x)for x in p];h,n,j,d=F.nearest(q[0]);n=n if n.y<=0 else -n;roots.append((q[0]-h).dot(n)*1000)
  if not F.axis(q[0],q[1]):lost.append(i)
  for j,(a,b)in enumerate(zip(q,q[1:])):
   rad=float(max(r[j],r[j+1]))
   for label,car in [('eye',E)]+([('skin',S)]if j else []):
    key=(i,j,label);ax=car.hit(a,b);bad=not car.capsule(a,b,rad)
    if ax:axis.add(key)
    if bad:cap.add(key)
    mm=min(car.tree.find_nearest(a.lerp(b,k/8))[3]for k in range(9))-rad
    if label=='skin':skinmin=min(skinmin,mm)
    else:eyemin=min(eyemin,mm)
    if bad or ax:margin[key]=mm*1000
 return {'root_signed_mm':(min(roots),max(roots)),'lost':lost,'axis':axis,'cap':cap,'margin_mm':margin,'min_skin_mm':skinmin*1000,'min_eye_mm':eyemin*1000}

def _pair_report(a,b):
 axnew=sorted(b['axis']-a['axis']);capnew=sorted(b['cap']-a['cap']);common=b['cap']&a['cap']
 worsened=sorted(k for k in common if b['margin_mm'][k]<a['margin_mm'][k]-.0002)
 return {'root_signed_mm_old_new':[a['root_signed_mm'],b['root_signed_mm']],'lost_old_new':[len(a['lost']),len(b['lost'])],'axis_count_old_new':[len(a['axis']),len(b['axis'])],'capsule_or_uncertain_old_new':[len(a['cap']),len(b['cap'])],'new_axis':axnew,'new_capsule_or_uncertain':[(k,b['margin_mm'].get(k))for k in capnew],'inherited_margin_worsened_gt_00002mm':[(k,a['margin_mm'][k],b['margin_mm'][k])for k in worsened],'min_sampled_skin_margin_mm_old_new':[a['min_skin_mm'],b['min_skin_mm']],'min_sampled_eye_margin_mm_old_new':[a['min_eye_mm'],b['min_eye_mm']],'inherited_cases_old_new':[[ (k,a['margin_mm'][k])for k in sorted(a['cap'])],[ (k,b['margin_mm'][k])for k in sorted(b['cap'])]]}
def _pass(r):
 return r['root_signed_mm_old_new'][1][1]<0 and not r['lost_old_new'][1] and not(r['new_axis']or r['new_capsule_or_uncertain']or r['inherited_margin_worsened_gt_00002mm'])
def apply_lash_transport(scene,prefix,source_scene,source_prefix):
 assert scene!=source_scene and scene.name.startswith('25 |')
 F0,S0,E0=_surfaces(source_scene,source_prefix);F1,S1,E1=_surfaces(scene,prefix);assert np.array_equal(F0.T,F1.T)
 o=scene.objects[prefix+' | Lashes • strand groom'];old_o=source_scene.objects[source_prefix+' | Lashes • strand groom'];d=o.data
 assert len(o.users_scene)==1 and d.users==1 and len(d.materials)==1 and d.materials[0]==old_o.data.materials[0]
 P,R,N,A=_read(o);P0,R0,N0,A0=_read(old_o)
 assert set(A)==set(A0) and all(np.array_equal(A[k],A0[k])for k in A)
 tri=A['d33_attach_triangle'][:,0];w=A['d33_attach_bary'];reg=A['d33_region'][:,0];side=A['d33_side'][:,0];verts=F1.T[tri]
 oldTri=F0.V[verts];newTri=F1.V[verts];affected=np.any(oldTri!=newTri,axis=(1,2))
 assert not np.any(affected&(reg!=1)), 'Lower or unknown lash attachment changed; hold'
 out=P.copy();angles=[]
 for i in np.flatnonzero(affected):
  v0=oldTri[i];v1=newTri[i];rot=_rotation(v0,v1);q0=w[i]@v0;q1=w[i]@v1
  out[i]=(q1+(P[i].astype(float)-q0)@rot.T).astype('<f4');angles.append(float(np.degrees(np.arccos(np.clip((np.trace(rot)-1)/2,-1,1)))))
 oldLen=np.linalg.norm(np.diff(P.astype(float),axis=1),axis=2).sum(1);newLen=np.linalg.norm(np.diff(out.astype(float),axis=1),axis=2).sum(1)
 assert np.array_equal(out[~affected],P[~affected]);lengtherr=float(np.max(np.abs(oldLen-newLen))*1000);assert lengtherr<.0002
 a=_probe(P,R,F0,S0,E0);b=_probe(out,R,F1,S1,E1);rep=_pair_report(a,b)
 rep.update({'decision':'PASS'if _pass(rep)else 'HOLD','curves':len(P),'affected':int(affected.sum()),'affected_side_counts':np.bincount(side[affected],minlength=2).tolist(),'affected_parent_count':len(np.unique(tri[affected])),'lower_and_other_unaffected_exact':True,'length_error_model_mm_max':lengtherr,'root_move_model_mm_max':float(np.max(np.linalg.norm(out[:,0]-P[:,0],axis=1))*1000),'max_point_move_model_mm':float(np.max(np.linalg.norm(out-P,axis=2))*1000),'rotation_deg_max':max(angles)if angles else 0.,'position_sha256':_sha(out),'radius_sha256':_sha(R),'method':'Same native ordered triangle parent and barycentric anchor, closest proper rigid frame rotation, preserves strand length/taper/radius and original attachment attrs; first exit, axis and conservative adaptive max-radius guard against actual skin and ocular surfaces. No dynamic claim.'})
 print('D39_LASH_TRANSPORT',rep,flush=True)
 if not _pass(rep):return rep
 d.attributes['position'].data.foreach_set('vector',out.reshape(-1,3).ravel());bpy.context.view_layer.update()
 P2,R2,N2,A2=_read(o);assert np.array_equal(P2,out) and all(np.array_equal(A2[k],A[k])for k in A if k!='position') and np.array_equal(N2,N)
 return rep

def apply_lashes(scene,prefix):
    source=next(s for s in bpy.data.scenes if s.name.startswith('22 |'))
    return apply_lash_transport_corrected(scene,prefix,source,'D36')

def _repair_distal(p,r,skin,eyes,bad_j,max_lift_mm=.30,aim_mm=.02):
 K=len(p);first=min(bad_j)
 if first<max(2,K-5):return None
 worst=None
 for j in range(first,K-1):
  a,b=Vector(p[j]),Vector(p[j+1]);rad=float(max(r[j],r[j+1]))
  for k in range(17):
   x=a.lerp(b,k/16);q,n,_,_=skin.tree.find_nearest(x)
   if n.y>0:n=-n
   sg=(x-q).dot(n)-rad
   if worst is None or sg<worst[0]:worst=(sg,np.asarray(n,dtype=float),np.asarray(x,dtype=float))
 n=worst[1]
 if n[1]>=0:return None
 pivots=[]
 for joint in range(max(4,first-4),max(3,first-7),-1):
  pivot=p[joint].astype(float);arm=worst[2]-pivot;axis=np.cross(arm,n);alen=np.linalg.norm(axis)
  if alen<1e-10:continue
  axis/=alen;relative=p[joint+1:].astype(float)-pivot;perp=relative-relative@axis[:,None]*axis
  lever=float(np.linalg.norm(perp,axis=1).max())
  if lever<1e-7:continue
  x,y,z=axis;cross=np.array([[0,-z,y],[z,0,-x],[-y,x,0]],float)
  pivots.append((joint,pivot,axis,relative,lever,cross))
 for amp in np.arange(.02,max_lift_mm+1e-9,.01):
  for joint,pivot,axis,relative,lever,cross in pivots:
   theta=2*np.arcsin(min(.999,amp*.001/(2*lever)))
   rot=np.eye(3)*np.cos(theta)+cross*np.sin(theta)+np.outer(axis,axis)*(1-np.cos(theta))
   pp=p.copy();pp[joint+1:]=(pivot+relative@rot.T).astype('<f4')
   assert np.array_equal(pp[:joint+1],p[:joint+1])
   shift=float(np.max(np.linalg.norm(pp-p,axis=1))*1000)
   if shift>max_lift_mm+.0001:continue
   ok=True;mn=1.
   for j,(a,b) in enumerate(zip(pp[:-1],pp[1:])):
    rad=float(max(r[j],r[j+1]))
    if eyes.hit(a,b)or not eyes.capsule(a,b,rad):ok=False;break
    if j and (skin.hit(a,b)or not skin.capsule(a,b,rad+(aim_mm*.001 if j>=first else 0.))):ok=False;break
    if j>=first:
     a0,b0=Vector(a),Vector(b)
     mn=min(mn,min(skin.tree.find_nearest(a0.lerp(b0,k/8))[3]for k in range(9))-rad)
   if ok:
    for q0 in pp[joint+1:]:
     q,n0,_,_=skin.tree.find_nearest(Vector(q0));n0=n0 if n0.y<=0 else -n0
     if (Vector(q0)-q).dot(n0)<=0:ok=False;break
   if ok:return pp,{'start_control':int(joint),'full_at_control':int(first),'amplitude_mm':float(amp),'joint_rotation_deg':float(np.degrees(theta)),'changed_controls':int(np.any(pp!=p,axis=1).sum()),'actual_max_lift_mm':shift,'distal_sampled_min_skin_margin_mm':float(mn*1000)}
 return None

def apply_lash_transport_corrected(scene,prefix,source_scene,source_prefix,max_lift_mm=.30,aim_mm=.02):
 assert scene!=source_scene and scene.name.startswith('25 |')
 F0,S0,E0=_surfaces(source_scene,source_prefix);F1,S1,E1=_surfaces(scene,prefix);assert np.array_equal(F0.T,F1.T)
 o=scene.objects[prefix+' | Lashes • strand groom'];old_o=source_scene.objects[source_prefix+' | Lashes • strand groom'];d=o.data
 assert len(o.users_scene)==1 and d.users==1 and len(d.materials)==1 and d.materials[0]==old_o.data.materials[0]
 P,R,N,A=_read(o);P0,R0,N0,A0=_read(old_o)
 assert set(A)==set(A0) and all(np.array_equal(A[k],A0[k])for k in A)
 tri=A['d33_attach_triangle'][:,0];w=A['d33_attach_bary'];reg=A['d33_region'][:,0];side=A['d33_side'][:,0];verts=F1.T[tri]
 oldTri=F0.V[verts];newTri=F1.V[verts];affected=np.any(oldTri!=newTri,axis=(1,2));assert not np.any(affected&(reg!=1))
 rigid=P.copy();angles=[]
 for i in np.flatnonzero(affected):
  v0=oldTri[i];v1=newTri[i];rot=_rotation(v0,v1);q0=w[i]@v0;q1=w[i]@v1
  rigid[i]=(q1+(P[i].astype(float)-q0)@rot.T).astype('<f4');angles.append(float(np.degrees(np.arccos(np.clip((np.trace(rot)-1)/2,-1,1)))))
 a=_probe(P,R,F0,S0,E0);b=_probe(rigid,R,F1,S1,E1);before=_pair_report(a,b)
 print('D39_LASH_BEFORE_DISTAL',before,flush=True)
 out=rigid.copy();corrections={};bad=set(b['axis']-a['axis'])|set(b['cap']-a['cap'])
 if b['lost'] or b['root_signed_mm'][1]>=0 or any(label!='skin' or not affected[i] or j<max(2,P.shape[1]-5) for i,j,label in bad):
  return {'decision':'HOLD','reason':'Not a distal upper-lash skin-only failure','before':before}
 for i in sorted({k[0]for k in bad}):
  result=_repair_distal(rigid[i],R[i],S1,E1,{j for k,j,label in bad if k==i},max_lift_mm,aim_mm)
  if result is None:return {'decision':'HOLD','reason':'Bounded distal repair not certified','curve_id':i,'before':before,'partial_repairs':corrections}
  out[i],corrections[i]=result
 assert np.array_equal(out[~affected],P[~affected]) and np.array_equal(out[:,:2],rigid[:,:2])
 oldLen=np.linalg.norm(np.diff(P.astype(float),axis=1),axis=2).sum(1);newLen=np.linalg.norm(np.diff(out.astype(float),axis=1),axis=2).sum(1)
 lengtherr=float(np.max(np.abs(oldLen-newLen))*1000);assert lengtherr<.0002 and np.max(np.abs(oldLen-newLen)/oldLen)<.02
 c=_probe(out,R,F1,S1,E1);rep=_pair_report(a,c)
 rep.update({'decision':'PASS'if _pass(rep)else 'HOLD','curves':len(P),'affected':int(affected.sum()),'affected_side_counts':np.bincount(side[affected],minlength=2).tolist(),'affected_parent_count':len(np.unique(tri[affected])),'lower_and_other_unaffected_exact':True,'length_error_model_mm_max':lengtherr,'root_move_model_mm_max':float(np.max(np.linalg.norm(out[:,0]-P[:,0],axis=1))*1000),'max_point_move_model_mm':float(np.max(np.linalg.norm(out-P,axis=2))*1000),'rotation_deg_max':max(angles)if angles else 0.,'position_sha256':_sha(out),'radius_sha256':_sha(R),'pre_correction':before,'corrected_shafts':len(corrections),'corrected_points':sum(r['changed_controls']for r in corrections.values()),'actual_max_distal_lift_mm':max((r['actual_max_lift_mm']for r in corrections.values()),default=0.),'distal_safety_target_mm':aim_mm,'corrections':corrections,'method':'Same native ordered triangle barycentric anchor and proper closest rigid frame; one bounded proper distal rotation about fixed existing joint only of failed upper shafts, no root/first-segment/radius/material/lower edit, full conservative max-radius + target extra clearance on lifted distal points, no dynamic claim.'})
 print('D39_LASH_CORRECTED',rep,flush=True)
 if not _pass(rep):return rep
 d.attributes['position'].data.foreach_set('vector',out.reshape(-1,3).ravel());bpy.context.view_layer.update()
 P2,R2,N2,A2=_read(o);assert np.array_equal(P2,out) and all(np.array_equal(A2[k],A[k])for k in A if k!='position') and np.array_equal(N2,N)
 return rep
