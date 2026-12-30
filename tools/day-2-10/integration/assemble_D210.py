"""Create isolated, editable Scene 16 from a verified historical 15-scene native file.
All component modules are explicit, tested, in-place functions with (scene,prefix).
No source media, external image references, animation or modification of historical scenes.
"""
import argparse,hashlib,importlib.util,sys,json,math
from mathutils import Vector
from pathlib import Path
import bpy

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('source',type=Path); p.add_argument('output',type=Path)
p.add_argument('--expected-sha',required=True)
p.add_argument('--component-report',type=Path,help='New local JSON with component return summaries.')
p.add_argument('--presets',type=Path,help='Optional approved whole-portrait fixture JSON; only new native camera and studio change.')
p.add_argument('--component',action='append',default=[],metavar='FILE:CALLABLE',
               help='Ordered local module with in-place callable (scene, prefix="D210").')
a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
src,out=a.source.resolve(),a.output.resolve()
if src==out or out.exists() or (a.component_report and a.component_report.exists()):raise ValueError('Use new outputs; no overwrites.')
with src.open('rb') as h:
 if hashlib.file_digest(h,'sha256').hexdigest()!=a.expected_sha.lower():raise ValueError('Input fingerprint mismatch.')
bpy.ops.wm.open_mainfile(filepath=str(src),load_ui=False,use_scripts=False)
scenes={int(s.name[:2]):s for s in bpy.data.scenes}
assert set(scenes)==set(range(1,16)) and len(scenes)==len(bpy.data.scenes)
base=scenes[15]; std=scenes[1]
new=bpy.data.scenes.new('16 | Portrait optics • Editable study')
new.unit_settings.system=base.unit_settings.system
new.unit_settings.scale_length=base.unit_settings.scale_length
new['scope']='Static editable portrait study. Historical scenes preserved. No new claim of identity approval.'
new['archive']='Historical scenes 01–15 unchanged; original B remains active on opening.'
new['source_media']='No photographs or video are used as texture or embedded in this native document.'

def renamed(name):
 if name.startswith('D29 | '):return 'D210 | '+name[6:]
 return 'DAY-2-10 | Editable portrait and ocular assembly' if name.startswith('DAY-2-9 |') else 'D210 | '+name
def dup_collection(src_c,parent):
 c=bpy.data.collections.new(renamed(src_c.name));parent.children.link(c)
 c.hide_render=src_c.hide_render
 for ob in src_c.objects:
  assert ob not in mapping, ('Shared object within Scene 15',ob.name)
  x=ob.copy();x.name=renamed(ob.name)
  if x.data:x.data=ob.data.copy()
  assert x.data is None or x.data!=ob.data
  c.objects.link(x);mapping[ob]=x
 for d in src_c.children:dup_collection(d,c)
 return c

mapping={}
for col in base.collection.children:dup_collection(col,new.collection)
assert len(mapping)==len(base.objects)
for old,cl in mapping.items():
 if old.parent:
  assert old.parent in mapping
  cl.parent=mapping[old.parent];cl.matrix_parent_inverse=old.matrix_parent_inverse.copy()
 # Reject unremapped historical target pointers. Current source has no relevant drivers.
 for m in cl.modifiers:
  for prop in m.bl_rna.properties:
   if prop.type=='POINTER' and not prop.is_readonly:
    value=getattr(m,prop.identifier,None)
    if isinstance(value,bpy.types.Object) and value in mapping:setattr(m,prop.identifier,mapping[value])
 for m in cl.constraints:
  for prop in m.bl_rna.properties:
   if prop.type=='POINTER' and not prop.is_readonly:
    value=getattr(m,prop.identifier,None)
    if isinstance(value,bpy.types.Object) and value in mapping:setattr(m,prop.identifier,mapping[value])
new.camera=mapping[base.camera]
new.world=base.world.copy();new.world.name='D210 | Neutral daylight world'
for key in ('engine','resolution_x','resolution_y','resolution_percentage','use_compositing','use_sequencer','film_transparent'):
 setattr(new.render,key,getattr(base.render,key))
for key in ('device','samples','seed','use_denoising','max_bounces','diffuse_bounces','glossy_bounces','transmission_bounces','transparent_max_bounces'):
 setattr(new.cycles,key,getattr(base.cycles,key))
for key in ('view_transform','look','exposure','gamma'):
 setattr(new.view_settings,key,getattr(base.view_settings,key))
new.render.filepath='//render.png'
day=new.view_layers[0];day.name='Daylight | dressed study';day.use=True
clear=new.view_layers.new('Daylight | no groom');clear.use=False
clay=new.view_layers.new('Clay | bare head');clay.use=False
clay.material_override=bpy.data.materials['D25 | geometric clay']
def layers(lc):
 yield lc
 for ch in lc.children:yield from layers(ch)
for vl in new.view_layers:
 for lc in layers(vl.layer_collection):
  if 'datums' in lc.name.lower():lc.exclude=True
  if vl==clay and 'Corneal shell' in lc.name:lc.exclude=True

def load_component(path,name):
 f=Path(path).resolve();sys.path.insert(0,str(f.parent))
 spec=importlib.util.spec_from_file_location(name,str(f));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

bpy.context.window.scene=new
bpy.context.window.view_layer=day
bpy.context.view_layer.update()
component_results={}
for idx,desc in enumerate(a.component):
 path,fn=desc.rsplit(':',1); m=load_component(path,f'd210_component_{idx}')
 result=getattr(m,fn)(new,prefix='D210')
 if isinstance(result,dict) and result.get('decision')=='HOLD':raise ValueError('Component gate HOLD: '+fn)
 component_results[fn]=result
 print('COMPONENT APPLIED',fn,type(result).__name__)
 bpy.context.view_layer.update()

# Configure the one native scene camera for full dressed framing, using the same
# model-only fixture prescribed for controlled daylight proofs. Old studio untouched.
if a.presets:
 cfg=json.loads(a.presets.read_text())
 mode=cfg['modes']['head_front']; targ=Vector([mode['x'],*mode.get('target_yz',cfg['focal_target_yz'])])
 az,el=map(math.radians,(mode['az'],mode['el']))
 offset=Vector((math.sin(az)*math.cos(el),-math.cos(az)*math.cos(el),math.sin(el)))
 cam=new.camera;cam.location=targ+offset*mode['distance'];cam.rotation_euler=(-offset).to_track_quat('-Z','Y').to_euler()
 cam.data.type=mode['projection'];cam.data.ortho_scale=mode['span'];cam.data.sensor_fit='HORIZONTAL'
 cam.data.clip_start=cfg['camera']['clip_start'];cam.data.clip_end=cfg['camera']['clip_end'];cam.data.dof.use_dof=False
 new.render.resolution_x,new.render.resolution_y=mode['size'];new.render.resolution_percentage=100
 new.render.use_compositing=False;new.render.use_sequencer=False;new.render.film_transparent=False
 new.cycles.samples=mode.get('samples',cfg['style']['samples']);new.cycles.use_denoising=bool(cfg['style'].get('denoise',False));new.cycles.use_adaptive_sampling=bool(cfg['style'].get('adaptive',False))
 new.world.use_nodes=True; bg=new.world.node_tree.nodes.get('Background')
 bg.inputs['Color'].default_value=(*cfg['world']['rgb'],1.);bg.inputs['Strength'].default_value=cfg['world']['strength']
 lamps=[new.objects['D210 | '+n] for n in ('Window','Fill','Edge')]
 for la,(_,location,width,power,height) in zip(lamps,cfg['lights']['window_left']):
  la.location=location;la.rotation_euler=(Vector(cfg['light_aim'])-la.location).to_track_quat('-Z','Y').to_euler()
  la.data.shape='DISK' if height is None else 'RECTANGLE';la.data.energy=power;la.data.size=width
  if height is not None:la.data.size_y=height

# Distinguish ocular inspection from clay. Daylight no-groom retains the transparent cornea.
for vl in (clear,clay):
 for lc in layers(vl.layer_collection):
  if ('groom' in lc.name.lower() or 'lash' in lc.name.lower() or 'brow' in lc.name.lower()) and lc.name.startswith('D210 |'):
   lc.exclude=True
assert len(bpy.data.scenes)==16
assert not (bpy.data.images or bpy.data.libraries or bpy.data.texts or bpy.utils.blend_paths() or any(x.library_weak_reference for x in bpy.data.user_map()))
assert not any(o.type=='ARMATURE' for o in new.objects)
bpy.context.window.scene=std;bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True,relative_remap=True)
if a.component_report:a.component_report.write_text(json.dumps(component_results,ensure_ascii=False,indent=2,default=str)+'\n')
