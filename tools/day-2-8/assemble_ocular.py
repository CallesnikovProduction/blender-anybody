"""Create an editable, isolated ocular experiment from a verified historical portrait .blend.
No source photographs, external textures, pose drivers, or publishable binary paths.
Run inside Blender 4.3.2 with --disable-autoexec and --python-exit-code 1.
Use separately reviewed in-place modules for geometry and optics. An unmodified transport
witness may be made without those modules. All historical scenes remain read-only.
"""
import argparse,hashlib,importlib.util,sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('source',type=Path);p.add_argument('output',type=Path)
p.add_argument('--expected-sha',required=True,help='SHA-256 of separately authorized historical portrait')
p.add_argument('--geometry',type=Path);p.add_argument('--optics',type=Path)
p.add_argument('--variant',help='Named eye-optics implementation (requires --geometry and --optics)')
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src,out=a.source.resolve(),a.output.resolve()
if (a.optics is None)!=(a.variant is None) or (a.optics and not a.geometry):raise ValueError('Optics and a named variant require verified geometry.')
if src==out or out.exists():raise ValueError('Source and new output must differ; no overwrites.')
with src.open('rb') as h:
 if hashlib.file_digest(h,'sha256').hexdigest()!=a.expected_sha.lower():raise ValueError('Input fingerprint mismatch.')
bpy.ops.wm.open_mainfile(filepath=str(src),load_ui=False,use_scripts=False)
scenes={int(s.name[:2]):s for s in bpy.data.scenes};assert len(scenes)==len(bpy.data.scenes)==13 and set(scenes)==set(range(1,14))
base=scenes[13];std=scenes[1]
new=bpy.data.scenes.new('14 | Ocular optics • Editable study');new.unit_settings.system=base.unit_settings.system;new.unit_settings.scale_length=base.unit_settings.scale_length
new['scope']='Static ocular study on a preserved portrait. No new claim of identity approval or animation.'
new['archive']='Historical scenes 01–13 unchanged; B remains active on opening.'
new['medium model']='No photographic data or calibrated biological refractive media.'

def collection(parent,name):
 c=bpy.data.collections.new(name);parent.children.link(c);return c

def dup(o,name,c):
 x=o.copy();x.name=name
 if x.data:x.data=o.data.copy()
 c.objects.link(x);return x
root=collection(new.collection,'DAY-2-8 | Editable portrait and anterior eye assembly')
ske=collection(root,'D28 | Preserved face and lids')
vault=collection(root,'D28 | Preserved crown and support')
parts={role:collection(root,'D28 | '+role+' pair') for role in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle')}
markers=collection(root,'D28 | Model-only ocular datums (optional)');markers.hide_render=True
rig=collection(new.collection,'D28 | Studio controls')
roles={'FaceFit and folded lid margins':ske,'Cranial vault and cervical support':vault}
for role,key in parts.items():
 for side in ('R','L'):roles[f'{role} {side}']=key
for side in ('R','L'):roles[f'Optical axis {side}']=markers
for role,target in roles.items():
 src_ob=base.objects['D27 | '+role];cl=dup(src_ob,'D28 | '+role,target)
 assert len(cl.modifiers)==len(src_ob.modifiers) and len(cl.material_slots)==len(src_ob.material_slots)
 assert all(old.material==n.material and old.link==n.link for old,n in zip(src_ob.material_slots,cl.material_slots))
for ob in base.objects:
 if ob.type not in ('CAMERA','LIGHT'):continue
 assert ob.name.startswith('D27 | ');clone=dup(ob,ob.name.replace('D27 | ','D28 | ',1),rig)
 if ob==base.camera:new.camera=clone
assert new.camera
new.world=base.world.copy();new.world.name='D28 | Neutral daylight world'
for key in ('engine','resolution_x','resolution_y','resolution_percentage','use_compositing','use_sequencer','film_transparent'):
 setattr(new.render,key,getattr(base.render,key))
for key in ('device','samples','seed','use_denoising','max_bounces','diffuse_bounces','glossy_bounces','transmission_bounces','transparent_max_bounces'):
 setattr(new.cycles,key,getattr(base.cycles,key))
new.cycles.max_bounces=max(new.cycles.max_bounces,16);new.cycles.transmission_bounces=max(new.cycles.transmission_bounces,14);new.cycles.glossy_bounces=max(new.cycles.glossy_bounces,12)
for key in ('view_transform','look','exposure','gamma'):
 setattr(new.view_settings,key,getattr(base.view_settings,key))
new.render.filepath='//render.png'
new.view_layers[0].name='Daylight | ocular optics'
clay=new.view_layers.new('Clay | without clear cornea');clay.use=False;clay.material_override=bpy.data.materials['D25 | geometric clay']
clay.layer_collection.children[root.name].children[parts['Corneal shell'].name].exclude=True
for ly in new.view_layers:ly.layer_collection.children[root.name].children[markers.name].exclude=True

def load_internal(file,name):
 f=file.resolve();sys.path.insert(0,str(f.parent));spec=importlib.util.spec_from_file_location(name,str(f));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
bpy.context.window.scene=new;bpy.context.view_layer.update()
if a.geometry:
 m=load_internal(a.geometry,'d28_geometry');r=m.apply_eye_geometry(new,prefix='D28');print('GEOMETRY MODULE RETURN TYPE',type(r).__name__)
if a.optics:
 m=load_internal(a.optics,'d28_surface');r=m.apply_eye_optics(new,prefix='D28',variant=a.variant);print('OPTICS MODULE RETURN TYPE',type(r).__name__)
 new['optical build variant']=a.variant
assert len(bpy.data.scenes)==14
assert not (bpy.data.images or bpy.data.libraries or bpy.data.texts or bpy.utils.blend_paths() or any(x.library_weak_reference for x in bpy.data.user_map()))
assert not any(o.type in {'CURVES','ARMATURE'} for o in new.objects)
bpy.context.window.scene=std;bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True,relative_remap=True)
