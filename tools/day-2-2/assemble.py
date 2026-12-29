"""Blender 4.3: --factory-startup --disable-autoexec -P build_master.py -- BASELINE VARIANT OUT [--replacement SOURCE ...].
Inputs are explicitly supplied, local authorized scenes. No photograph is required or embedded.
All file changes stay in OUT. New scenes use clean clay by default, unmodified native control remains available."""
import argparse,sys,bpy,math
from pathlib import Path
from mathutils import Vector
p=argparse.ArgumentParser()
p.add_argument('baseline',type=Path);p.add_argument('variant',type=Path);p.add_argument('out',type=Path)

a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);base=a.baseline.resolve();var=a.variant.resolve();out=a.out.resolve()
if out in [base,var]:raise ValueError('Refusing to overwrite input')
out.parent.mkdir(parents=True,exist_ok=True)
# Direct local build avoids strong AND weak library links introduced by Append.
# Only this candidate is opened. Verify original compatibility by explicit read-only fingerprint afterward.
import hashlib
if hashlib.sha256(base.read_bytes()).hexdigest()!='8f57c14f8b203b8ddf5e585424d99c308d505f7049b0664c3939be6ee5e08253':raise ValueError('Wrong baseline reference')
bpy.ops.wm.open_mainfile(filepath=str(var),load_ui=False,use_scripts=False)
native=bpy.context.scene;native.name='03 | ORIGINAL D2B • appearance'
world=native.world;old_ctrl=bpy.data.collections['03 Neutral fixed lights and cameras']
orig_face=bpy.data.objects['ChippaFaceFit'];org_support=bpy.data.objects['D22B_IntegratedCervicalSupport']
orig_lower=[bpy.data.objects[n] for n in ('GenericCraniumClosure','GenericNeckShoulderWitness')]
eyes=[o for o in native.objects if o.name.startswith('Eye aperture and iris')]
assert len(eyes)==2
guides=bpy.data.collections['HEAD_GUIDES']
native.collection.children.unlink(guides);guides.hide_viewport=False;guides.hide_render=False
support_coll=org_support.users_collection[0];native.collection.children.unlink(support_coll)
def duplicate(o,name):
    n=o.copy();n.data=o.data.copy();n.name=name;return n
def basis(o):
    if o.data.shape_keys:
        for k in o.data.shape_keys.key_blocks[1:]:k.value=0.0
        coord=[tuple(x.co) for x in o.data.shape_keys.key_blocks[0].data]
        o.shape_key_clear()
        for v,co in zip(o.data.vertices,coord):v.co=co
        o.data.update()
def scrub_experiment_tag(o):
    for k in list(o.keys()):
        if k.startswith('D22-C-') or k.startswith('D22_A_'):del o[k]
do_exp=orig_face.data.shape_keys is not None
if do_exp:
    exp_face=duplicate(orig_face,'EXP C | Face')
    exp_support=duplicate(org_support,'EXP C | Cervical support and linked cheek rim')
for o in [orig_face,*orig_lower,org_support]:
    basis(o);scrub_experiment_tag(o)
    o.hide_viewport=False;o.hide_render=False
    try:o.hide_set(False)
    except RuntimeError:pass
org_support.name='D22 | D22B_IntegratedCervicalSupport';new_lower=[org_support]
# Regenerate only the two cervical guides for the B weld; facial landmarks are unchanged.
import runpy
res=runpy.run_path(str(Path(__file__).with_name('align_guides_to_B.py')))
if res['align_support_guides'](org_support,guides)!=66:raise RuntimeError('B ring changed')
for o in guides.all_objects:o.show_in_front=True
for layer in native.view_layers:layer.use=layer.name=='Reference D'
gray=bpy.data.materials.new('D22 | neutral diagnostic clay');gray.diffuse_color=(.4,.4,.4,1);gray.use_nodes=True
n=gray.node_tree.nodes.get('Principled BSDF');n.inputs['Base Color'].default_value=(.4,.4,.4,1);n.inputs['Roughness'].default_value=.79
def coll(name,obs):
 c=bpy.data.collections.new(name)
 for o in obs:c.objects.link(o)
 return c
face=coll('Face and orbital inserts | unchanged',[orig_face,*eyes])
old=coll('Base | original shell and neck',orig_lower)
new=coll('Edited support | day 2.2',new_lower)
def studio(name):
 s=bpy.data.scenes.new(name);s.world=world;s.unit_settings.system='METRIC';s.unit_settings.scale_length=1
 s.collection.children.link(old_ctrl);s.camera=bpy.data.objects['three-quarter-left']
 s.render.engine='CYCLES';s.cycles.samples=32;s.cycles.seed=17;s.cycles.use_denoising=False;s.cycles.device='CPU'
 s.view_settings.view_transform=native.view_settings.view_transform;s.view_settings.look=native.view_settings.look;s.view_settings.exposure=native.view_settings.exposure
 s.render.resolution_x=560;s.render.resolution_y=620;s.render.resolution_percentage=100;s.render.image_settings.file_format='PNG';s.render.film_transparent=False;s.render.filepath='//render.png'
 return s
def link(s,*cs):
 for c in cs:s.collection.children.link(c)
def clay(s):s.view_layers[0].material_override=gray
current=studio('01 | DAY-2-2 • editable form');link(current,face,new,guides);clay(current)
current.view_layers[0].layer_collection.children[guides.name].exclude=True
control=studio('02 | D2B • baseline clay');link(control,face,old);clay(control)
scaffold=studio('04 | HEAD_GUIDES • construction');link(scaffold,guides)
port=studio('05 | DAY-2-2 • appearance');link(port,new)
for c in native.collection.children:
 if c not in (old_ctrl,bpy.data.collections['02 Generic invisible-side witness • not reconstructed']): port.collection.children.link(c)
# Match the original Reference D layer exclusions; material shares/shaders remain editable.
def layerwalk(l):
 yield l
 for c in l.children:yield from layerwalk(c)
src_ex={l.collection for l in layerwalk(native.view_layers['Reference D'].layer_collection) if l.exclude}
for l in layerwalk(port.view_layers[0].layer_collection):
 if l.collection in src_ex:l.exclude=True
if do_exp:
 experiment=studio('06 | EXPERIMENT C • cheek plane')
 expc=coll('EXPERIMENT | editable cheek alternatives',[exp_face,exp_support,*eyes]);link(experiment,expc);clay(experiment)
 for o in (exp_face,exp_support):o['variant_status']='Diagnostic alternative only. Not used in the master.'
for s in bpy.data.scenes:s.render.filepath='//render.png'
bpy.context.window.scene=current
for obj in current.objects:obj.select_set(False)
new_lower[0].select_set(True);bpy.context.view_layer.objects.active=new_lower[0]
for screen in bpy.data.screens:
 for area in screen.areas:
  for space in area.spaces:
   if space.type=='VIEW_3D':
    space.shading.type='SOLID';space.shading.color_type='SINGLE';space.shading.single_color=(.65,.65,.65);space.overlay.show_overlays=False
    space.region_3d.view_distance=.43;space.region_3d.view_location=(0,.015,-.022);space.region_3d.view_rotation=current.camera.rotation_euler.to_quaternion();space.region_3d.view_perspective='PERSP'
    space.clip_start=.001;space.clip_end=30
   if space.type=='FILE_BROWSER' and space.params:
    space.params.directory=b''
# Remove unused deduplicated loading scaffolding. Original scenes/layers remain.
bpy.data.orphans_purge(do_recursive=True)
# Appending can leave an empty library ID used solely as source bookkeeping.
for lib in list(bpy.data.libraries):
    linked=[u for u in bpy.data.user_map() if getattr(u,'library',None)==lib]
    if linked:raise ValueError('Dependency still linked rather than appended')
    bpy.data.libraries.remove(lib)
print('Embedded resource inspection',[(i.name,i.type,i.source) for i in bpy.data.images], [i.name for i in bpy.data.libraries],[i.name for i in bpy.data.texts]);
if any(i.type not in ('RENDER_RESULT','COMPOSITING') for i in bpy.data.images) or len(bpy.data.libraries) or len(bpy.data.texts):raise RuntimeError('Unexpected embedded/linked resource in handoff')
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True,relative_remap=True)
