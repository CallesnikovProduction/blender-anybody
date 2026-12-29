"""Private conditional D builder. Requires an Art Director-approved, camera-tested parameter JSON.
Blender -b --disable-autoexec <character-geometry.blend> -P build_D.py -- <decision.json> <work_out>.
Old B/C scene objects are not modified; actual D uses two same-index meshes, one driver.
"""
import bpy,json,sys,hashlib,collections
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
sys.path.insert(0,str(Path(__file__).parent))
from d23_field import delta,validate
argv=sys.argv[sys.argv.index('--')+1:]
decision=Path(argv[0]);out=Path(argv[1]);out.mkdir(exist_ok=True)
j=json.loads(decision.read_text())
assert hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest()=='c2485c966f17363ceb10e8987a793cbf0b92e5a020c1f239daba90ef9621f5a0'
assert j.get('permitted_role') in ('diagnostic_export','comparison_only')
assert j.get('evidence_sha256') and j.get('label')
width=float(j['width_m']);depth=float(j['depth_m']);validate(width,depth)
assert bool(width) != bool(depth),'Build one isolated axis only'
# Original B remains separate; new scene shares cameras but not affected mesh datablocks.
bs=next(s for s in bpy.data.scenes if s.name.startswith('01 |'));ds=bs.copy();ds.name='07 | EXPERIMENT D • cheek depth';ds.use_fake_user=True
base={k:bs.objects[n] for k,n in [('face','ChippaFaceFit'),('support','D22 | D22B_IntegratedCervicalSupport')]}
def contains_geometry(col):
 return any(o.name in col.all_objects for o in base.values())
for c in list(ds.collection.children):
 if not contains_geometry(c):continue
 # Retain all other render dependencies in the copied branch, without altering B.
 def clone_structure(parent,src):
  target=bpy.data.collections.new('D23 | '+src.name);parent.children.link(target)
  for o in src.objects:
   if o not in base.values():target.objects.link(o)
  for node in src.children:clone_structure(target,node)
  return target
 ds.collection.children.unlink(c);clone_structure(ds.collection,c)
assert not any(o.name in ds.objects for o in base.values())
dcol=bpy.data.collections.new('D23 | candidate D surface');ds.collection.children.link(dcol)
ctrl=bpy.data.objects.new('D23 | Compare B and D',None);dcol.objects.link(ctrl);ctrl.empty_display_type='PLAIN_AXES';ctrl.empty_display_size=.014;ctrl.location=(.105,.075,-.094)
ctrl['D mix']=1.0;ctrl.id_properties_ui('D mix').update(min=0.,max=1.,description='0 = original B, 1 = working diagnostic D. Drives face and shell jointly.')
ctrl['status']='Independent likeness not yet verified.';ctrl['axis_basis']='+X radial width; +Y posterior. Shared field across both meshes.'
work={};evidence={'variant':j,'baseline_verification':{},'affected_by_index':{},'qa':{}}
for k,o in base.items():
 new=o.copy();new.data=o.data.copy();new.name=('D23 | Face' if k=='face' else 'D23 | Cervical support and coordinate-matched rim');dcol.objects.link(new)
 b=new.shape_key_add(name='Basis',from_mix=False);d=new.shape_key_add(name='D23 | '+j['label'],from_mix=False)
 inv=o.matrix_world.inverted()
 nn=[];pts=[];ids=[]
 for i,p in enumerate(o.data.vertices):
  xyz=o.matrix_world@p.co; v=xyz+Vector(delta(xyz,width,depth)); d.data[i].co=inv@v
  nn.append(v);pts.append(xyz)
  if (v-xyz).length>1e-8:ids.append({'vid':i,'B_m':list(xyz),'D_m':list(v),'delta_mm':list((v-xyz)*1e3)})
 d.value=1.0;channel=d.driver_add('value');driver=channel.driver;driver.type='AVERAGE';var=driver.variables.new();var.name='d';var.type='SINGLE_PROP';var.targets[0].id=ctrl;var.targets[0].data_path='["D mix"]'
 p=[tuple(x.vertices) for x in new.data.polygons]; uv=[l.name for l in new.data.uv_layers]
 def inspect(v):
  e=collections.Counter(tuple(sorted((f[i-1],f[i]))) for f in p for i in range(len(f)))
  tree=BVHTree.FromPolygons(v,p,all_triangles=True);pp=[set(x) for x in p]
  return {'edges':len(e),'boundary_edges':sum(x==1 for x in e.values()),'multi_face_edges':sum(x>2 for x in e.values()),
          'self_intersections_not_sharing_vertex':sum(1 for i,j in tree.overlap(tree) if i<j and not (pp[i]&pp[j])),
          'min_area_mm2':min((v[b]-v[a]).cross(v[c]-v[a]).length/2*1e6 for a,b,c in p)}
 work[k]=(pts,nn,p,new)
 evidence['affected_by_index'][k]=ids
 evidence['qa'][k]={'count_moved':len(ids),'largest_world_movement_mm':max(x.length for x in [a-b for a,b in zip(nn,pts)])*1000,'vertices':len(nn),'polygons':len(p),'uv_layers':uv,'B':inspect(pts),'D':inspect(nn)}
g=next(x for x in base['support'].vertex_groups if x.name.startswith('FaceRim_36_original_indices')).index
pairs=[];f,n=work['face'][0],work['support'][0];fd,nd=work['face'][1],work['support'][1]
for v in base['support'].data.vertices:
 if any(x.group==g for x in v.groups):
  i=min(range(len(f)),key=lambda i:(f[i]-n[v.index]).length);pairs.append((i,v.index,(f[i]-n[v.index]).length*1e3,(fd[i]-nd[v.index]).length*1e3))
assert len(pairs)==36 and max(x[3] for x in pairs)<.00002
protected=[0,1,2,4,6,9,10,13,14,17,19,33,61,98,133,152,168,263,291,327,362,7,163,144,145,153,154,155,246,161,160,159,158,157,173,249,390,373,374,380,381,382,466,388,387,386,385,384,398]
evidence['baseline_verification']['protected_max_mm']=max((f[i]-fd[i]).length for i in protected)*1e3
assert evidence['baseline_verification']['protected_max_mm']<1e-7
evidence['baseline_verification']['face_support_rim_pairs_face_id_support_id_BgapMm_DgapMm']=pairs
for label,vv,sv in [('B',f,n),('D',fd,nd)]:
 fp,nsp=work['face'][2],work['support'][2];tf=BVHTree.FromPolygons(vv,fp,all_triangles=True);tn=BVHTree.FromPolygons(sv,nsp,all_triangles=True)
 col=[(i,j) for i,j in tf.overlap(tn) if min((vv[a]-sv[b]).length for a in fp[i] for b in nsp[j])>1e-6]
 evidence['baseline_verification'][label+'_nonseam_overlap']=len(col)
assert evidence['baseline_verification']['D_nonseam_overlap']==0
bpy.context.window.scene=ds
bpy.context.preferences.filepaths.save_version=0
(out/'D-indexed-delta.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
bpy.ops.wm.save_as_mainfile(filepath=str((out/'anatomy_D.blend').resolve()),compress=True)
