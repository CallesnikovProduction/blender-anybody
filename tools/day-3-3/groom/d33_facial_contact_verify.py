"""Read-only independent cold native facial fiber full 9-point contact guard.
Actual evaluated skin/support/pinna/closure and opaque/transparent eye surfaces.
Intended first root skin exit exempt from distal radius, no eye exemption.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parent))
from d33_facial_groom import Surface,physical,digest,qstat,eye_names

def verify(scene,prefix,safety_mm=.02):
 bpy.context.window.scene=scene
 if 'Daylight | dressed study' in scene.view_layers:bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study']
 bpy.context.view_layer.update();get=lambda n:scene.objects[prefix+' | '+n];face=Surface([get('FaceFit and folded lid margins')]);skin=Surface([get(n)for n in ('FaceFit and folded lid margins','Cranial vault and cervical support','External pinna R','External pinna L','Bust underside closure')]);eyes=Surface([scene.objects[n]for s in 'RL'for n in eye_names(prefix,s)]);out={}
 for n in ('Lashes','Brows'):
  o=get(n+' • strand groom');d=o.data;c=np.array([len(q.points)for q in d.curves],dtype='<i4');assert len(c) and np.all(c==c[0]);Q=np.empty((len(d.points),3),dtype='<f4');R=np.empty(len(Q),dtype='<f4');d.attributes['position'].data.foreach_get('vector',Q.ravel());d.attributes['radius'].data.foreach_get('value',R);Q=Q.reshape(-1,c[0],3);R=R.reshape(-1,c[0]);issues=[];signed=[];sm=[];em=[];missing=[]
  for i,(p,r)in enumerate(zip(Q,R)):
   v=[Vector(x)for x in p];h,no,j,dist=face.nearest(v[0]);signed.append((v[0]-h).dot(no if no.y<0 else -no)*1000)
   if not face.axis(v[0],v[1]):missing.append(i)
   issue,a,b=physical(skin,eyes,v,r,safety_mm*.001);sm.append(a*1000);em.append(b*1000)
   if issue:issues.append([i,issue])
  out[n]={'decision':'STATIC_PASS' if not issues and not missing and max(signed)<0 and min(signed)>-.3 else 'HOLD','curves':len(Q),'points':int(Q.size//3),'position_sha256':digest(Q),'radius_sha256':digest(R),'signed_root_mm':qstat(signed),'missing_face_first_exit_count':len(missing),'issues':issues[:40],'issue_count':len(issues),'min_distal_skin_margin_mm':float(min(sm)),'min_optical_margin_mm':float(min(em)),'per_curve_distal_skin_margin_mm':qstat(sm),'per_curve_optical_margin_mm':qstat(em),'method':'Full native piecewise segment axis; 9 samples max endpoint radius + safety margin, all actual carrier surfaces. Not exact continuous sweep or dynamic proof.'}
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--scene-index',type=int,required=True);p.add_argument('--prefix',required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--safety-mm',type=float,default=.02);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);h=hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest();assert h==a.expected_sha;scene,=[s for s in bpy.data.scenes if s.name.startswith(f'{a.scene_index:02d} |')];r={'source_sha256':h,'layers':verify(scene,a.prefix,a.safety_mm)};a.out.write_text(json.dumps(r,ensure_ascii=False,indent=2));print('FACIAL_CONTACT_COLD',[(k,v['decision'])for k,v in r['layers'].items()],flush=True)
