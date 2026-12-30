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
    return apply_lash_transport(scene,prefix,source,'D36')
