"""Independent read-only validation of saved native curve payload and selected geometric checks."""
from pathlib import Path
import bpy,sys,json,hashlib,math,random
import numpy as np
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parent))
from d29_native_groom import Surface,statistics
out=Path(sys.argv[-1]).resolve();here=Path(__file__).resolve().parent
if out.exists() or out.suffix!='.json':raise ValueError('Use a new JSON report path.')
s=next(x for x in bpy.data.scenes if x.name.startswith('15'));bpy.context.window.scene=s;bpy.context.view_layer.update()
face=Surface([s.objects['D29 | FaceFit and folded lid margins']])
skin=Surface([s.objects[n]for n in ('D29 | FaceFit and folded lid margins','D29 | Cranial vault and cervical support','D29 | External pinna R','D29 | External pinna L')])
eye=Surface([s.objects['D29 | '+o+' '+side]for o in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle')for side in 'LR'])
def read(o):
 d=o.data;count=np.array([len(c.points) for c in d.curves]);V=np.empty(len(d.points)*3,dtype='<f4');R=np.empty(len(d.points),dtype='<f4')
 d.attributes['position'].data.foreach_get('vector',V);d.attributes['radius'].data.foreach_get('value',R)
 return count,V.reshape(-1,3),R
def mesh_mark(o):
 e=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=e.to_mesh();m.calc_loop_triangles();v=np.asarray([tuple(e.matrix_world@x.co)for x in m.vertices],dtype='<f8');f=np.asarray([tuple(t.vertices)for t in m.loop_triangles],dtype='<i4');e.to_mesh_clear()
 return {'vertices':len(v),'triangles':len(f),'sha256':hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest()}
surfaces={n:mesh_mark(s.objects[n])for n in ('D29 | FaceFit and folded lid margins','D29 | Cranial vault and cervical support','D29 | External pinna R','D29 | External pinna L')}
result={'source_sha256':hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest(),'surfaces':surfaces,'layers':{},'legacy':{}}
for o in s.objects:
 if o.type!='CURVES' or not o.name.startswith('D29 | '):continue
 count,V,R=read(o);kind='scalp' if 'Scalp' in o.name else 'lash' if 'Lashes' in o.name else 'brow'
 recipient=skin if kind=='scalp' else face
 ends=np.cumsum(count);starts=np.r_[0,ends[:-1]]
 signed=[];floating=[];depth=[];badseg=[];eye_hits=[];near_thickness=[]
 rng=random.Random(123);N=len(starts)
 checked=range(N) if kind!='scalp' else range(0,N,5)
 for i,(l,h) in enumerate(zip(starts,ends)):
  q=Vector(V[l]);sv,ds,_,_=recipient.signed(q);signed.append(sv);depth.append(ds)
  if sv>.00010:floating.append(i)
  if i not in checked:continue
  strand=V[l:h]
  for k,(a,b) in enumerate(zip(strand,strand[1:])):
   aa,bb=Vector(a),Vector(b)
   hit=recipient.collision(aa,bb)
   if hit is not None and k>0:badseg.append([i,k])
   if kind!='scalp' and eye.collision(aa,bb) is not None:eye_hits.append([i,k])
   if k>0:
    mid=(aa+bb)*.5
    nearest=recipient.nearest(mid)
    if nearest[3]<float((R[l+k]+R[l+k+1])*.5):near_thickness.append([i,k])
 rec={'curves':N,'points':len(V),'position_sha256':hashlib.sha256(V.tobytes()).hexdigest(),'radius_sha256':hashlib.sha256(R.tobytes()).hexdigest(),'bounds_world':[V.min(axis=0).tolist(),V.max(axis=0).tolist()],
      'all_root_signed_mm':statistics(np.asarray(signed)*1000),'all_root_nearest_mm':statistics(np.asarray(depth)*1000),'floating_roots_over_0_10mm':len(floating),
      'checked_curve_count':len(checked),'distal_collision_count':len(badseg),'distal_collision_examples':badseg[:30],'optic_axis_collisions':len(eye_hits),
      'distal_midpoint_clearance_under_radius':len(near_thickness),'under_radius_examples':near_thickness[:30],
      'material_names':[m.name for m in o.data.materials if m],'parent':getattr(o.parent,'name',None)}
 result['layers'][o.name]=rec
for n in ('Chippa fibers','Chippa sparse outer fibers','Chippa root guide display'):
 if n in bpy.data.objects:
  o=bpy.data.objects[n];c,V,R=read(o);result['legacy'][n]={'curves':len(c),'points':len(V),'position_hash':hashlib.sha256(V.tobytes()).hexdigest(),'radius_hash':hashlib.sha256(R.tobytes()).hexdigest()}
out.write_text(json.dumps(result,ensure_ascii=False,indent=2))
print('REOPEN_GROOM_QA_COMPLETE')
