"""Assemble isolated static portrait variants from an exact human-to-3D G1 native file.
No importing from other files, camera-facing target drivers, reference media, or sculpt override.
Blender 4.3:`blender -b --factory-startup --disable-autoexec --python assemble_portrait.py -- BASE OUTPUT --expected-sha SHA256`.
Optional trusted local production modules expose apply_surface(scene,prefix=…,skin=…,optic=…) and
apply_gaze_in_place(scene,prefix=…,target=…); dependency files are explicit arguments, never embedded.
"""
import argparse,hashlib,importlib.util,sys
from pathlib import Path
import bpy
from mathutils import Vector
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('base',type=Path);p.add_argument('output',type=Path)
p.add_argument('--expected-sha',required=True,help='SHA-256 of the independently supplied authorized G1 baseline .blend')
p.add_argument('--surface',type=Path);p.add_argument('--skin',action='store_true');p.add_argument('--optic',action='store_true')
p.add_argument('--gaze',type=Path);p.add_argument('--target',nargs=3,type=float)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src,out=a.base.resolve(),a.output.resolve()
if src==out or out.exists():raise ValueError('The base and output must be different, and output must not exist.')
if bool(a.surface)!=bool(a.skin or a.optic):raise ValueError('Specify a module and --skin and/or --optic, or neither.')
if a.target and not a.gaze:raise ValueError('A target requires the gaze module.')
with src.open('rb') as fh:
 if hashlib.file_digest(fh,'sha256').hexdigest()!=a.expected_sha.lower():
  raise ValueError('The authorized G1 baseline does not match its supplied SHA-256.')
bpy.ops.wm.open_mainfile(filepath=str(src),load_ui=False,use_scripts=False)
legacy=dict((int(s.name[:2]),s) for s in bpy.data.scenes)
assert len(legacy)==len(bpy.data.scenes)==12 and set(legacy)==set(range(1,13))
base=legacy[12];new=bpy.data.scenes.new('13 | Portrait • Surface and static gaze')
new.unit_settings.system=base.unit_settings.system;new.unit_settings.scale_length=base.unit_settings.scale_length
new['scope']='Static portrait appearance study; no new identity approval, rig, photography, or retouched eyes from source media.'
new['preserved']='Historical scenes 01–12 remain available, active accepted scene 01 unchanged. Skin/eye material modules independent.'
new['baseline roles']='Crown, face, eyelid margin and neck from G1. Gaze is a fixed scene pick, never an animation/driver.'

def col(par,name):
 c=bpy.data.collections.new(name);par.children.link(c);return c
pack=col(new.collection,'DAY-2-7 | Editable portrait')
face=col(pack,'D27 | Face and head')
cap=col(pack,'D27 | Cranial support')
parts={n:col(pack,'D27 | '+n+' objects') for n in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle')}
axes=col(pack,'D27 | Static gaze witnesses')
rig=col(new.collection,'D27 | Studio controls')
allowed={'FaceFit and folded lid margins':face,'Cranial vault and cervical support':cap}
for role,c in parts.items():
 for side in 'RL':allowed[f'{role} {side}']=c
for side in 'RL':allowed[f'Optical axis {side}']=axes
assert len(allowed)==12

def copy(o,name,c):
 n=o.copy();n.name=name
 if o.data:n.data=o.data.copy()
 c.objects.link(n)
 return n
for role,c in allowed.items():
 orig=base.objects['D26 | '+role];ob=copy(orig,'D27 | '+role,c)
 assert len(ob.modifiers)==len(orig.modifiers)
 if ob.type=='MESH':
  assert not ob.data==orig.data
  assert all(x.material==y.material and x.link==y.link for x,y in zip(orig.material_slots,ob.material_slots))
for o in base.objects:
 if o.type not in {'LIGHT','CAMERA'}:continue
 assert o.name.startswith('D26 | ')
 dup=copy(o,o.name.replace('D26 | ','D27 | ',1),rig)
 if o==base.camera:new.camera=dup
assert new.camera
new.world=base.world.copy();new.world.name='D27 | Native neutral daylight'
for attr in ('engine','resolution_x','resolution_y','resolution_percentage','film_transparent','use_compositing','use_sequencer'):
 setattr(new.render,attr,getattr(base.render,attr))
for attr in ('device','samples','seed','use_denoising','max_bounces','transmission_bounces','transparent_max_bounces'):
 setattr(new.cycles,attr,getattr(base.cycles,attr))
for attr in ('view_transform','look','exposure','gamma'):
 setattr(new.view_settings,attr,getattr(base.view_settings,attr))
new.render.filepath='//render.png'
new.view_layers[0].name='Daylight | skin and optics'
clay=new.view_layers.new('Clay | only geometry');clay.use=False;clay.material_override=bpy.data.materials['D25 | geometric clay']
clay.layer_collection.children[pack.name].children[parts['Corneal shell'].name].exclude=True
axes.hide_render=True
bpy.context.window.scene=new;bpy.context.view_layer.update()

def imported(name,file):
 f=file.resolve();sys.path.insert(0,str(f.parent))
 x=importlib.util.spec_from_file_location(name,str(f));m=importlib.util.module_from_spec(x);x.loader.exec_module(m)
 return m
if a.gaze:
 g=imported('d27_anatomy',a.gaze)
 kwargs={'prefix':'D27'}
 if a.target:kwargs['target']=tuple(a.target)
 result=g.apply_gaze_in_place(new,**kwargs)
 new['gaze applied']='Static shared target checked on the working copy.'
 print('GAZE',result)
if a.surface:
 s=imported('d27_surface',a.surface)
 result=s.apply_surface(new,prefix='D27',source_prefix='D27',skin=a.skin,optic=a.optic)
 print('SURFACE',result)
for v in new.view_layers:v.layer_collection.children[pack.name].children[axes.name].exclude=True
assert all(o.type not in ('CURVES','ARMATURE') for o in new.objects)
assert not (bpy.data.images or bpy.data.texts or bpy.data.libraries or bpy.utils.blend_paths() or any(x.library_weak_reference for x in bpy.data.user_map()))
assert len(bpy.data.scenes)==13
bpy.context.window.scene=legacy[1]
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True,relative_remap=True)
