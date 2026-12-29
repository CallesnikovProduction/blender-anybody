"""Model-only integration. One portable working head collection with articulated eye components.
Run as: blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
  --python assemble_F_head.py -- F_CANDIDATE.blend OUTPUT.blend [--material-module MODULE.py]
The optional module must explicitly be supplied and expose apply_f_materials(scene, prefix=..., settings=..., certified_shells=...); no scripts are embedded.
"""
import argparse, sys, importlib.util
from pathlib import Path
import bpy
from mathutils import Vector

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('source',type=Path);p.add_argument('output',type=Path)
p.add_argument('--component-index',default='10')
p.add_argument('--material-module',type=Path,default=None)
p.add_argument('--certified-closed-shells',action='store_true')
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src,out=a.source.resolve(),a.output.resolve()
if src==out or out.exists():raise ValueError('Refusing to overwrite.')
bpy.ops.wm.open_mainfile(filepath=str(src),load_ui=False,use_scripts=False)
base=next(s for s in bpy.data.scenes if s.name.startswith('01 |'))
component=next(s for s in bpy.data.scenes if s.name.startswith(a.component_index+' |'))
roles={
 '01 | Sculpted face and upper/lower lids':('F25 | FaceFit and folded lid margins',),
 '02 | Scleral volumes':tuple(f'F25 | Scleral volume {c}' for c in 'RL'),
 '03 | Corneal shells':tuple(f'F25 | Corneal shell {c}' for c in 'RL'),
 '04 | Iris diaphragms':tuple(f'F25 | Iris diaphragm {c}' for c in 'RL'),
 '05 | Pupil baffles':tuple(f'F25 | Pupil baffle {c}' for c in 'RL'),
 '06 | Unchanged head support':('D22 | D22B_IntegratedCervicalSupport',),
 '07 | Ocular model datums (optional)':tuple(f'F25 | Optical axis {c}' for c in 'RL'),
}
if any(component.objects.get(n) is None for group in roles.values() for n in group):raise ValueError('F contract object missing.')
bpy.context.window.scene=component
whole=bpy.data.scenes.new('11 | F • Whole-head integration')
whole.unit_settings.system='METRIC';whole.unit_settings.scale_length=1
pack=bpy.data.collections.new('DAY-2-5 | editable F head')
whole.collection.children.link(pack)
whole['status']='Static whole-head integration candidate. Not a new accepted likeness or an animation rig.'
for name,items in roles.items():
    coll=bpy.data.collections.new('D25 '+name);pack.children.link(coll)
    for n in items:
        source=component.objects[n]
        if source.type=='MESH' and any(t in n for t in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle')):
            # Copy the object, retain its editable mesh and use object material-slot overrides.
            # A change in the whole-head material must never rewrite the source F component.
            obj=source.copy();obj.name='Head '+n;coll.objects.link(obj)
            for s in obj.material_slots:
                keep=s.material;s.link='OBJECT';s.material=keep
        else:coll.objects.link(source)
hair=bpy.data.collections.get('Chippa • Hair (native)')
if hair and len(hair.objects):
    optional=bpy.data.collections.new('D25 | Legacy native hair (off by default)')
    whole.collection.children.link(optional);optional.children.link(hair)
else:optional=None
lights=bpy.data.collections.new('D25 | Whole-head daylight and camera')
whole.collection.children.link(lights)
def make_camera(name,target,off,scale):
    d=bpy.data.cameras.new(name);o=bpy.data.objects.new(name,d);lights.objects.link(o)
    focus=Vector(target);o.location=focus+Vector(off);o.rotation_euler=(focus-o.location).to_track_quat('-Z','Y').to_euler()
    d.type='ORTHO';d.ortho_scale=scale;d.clip_start=.001;d.clip_end=8.
    return o
target=(.0002,.019,-.020)
whole.camera=make_camera('D25 | Whole-head daylight camera',target,(.21,-.57,.025),.283)
make_camera('D25 | Eye level',(.0002,-.032,.028),(0,-.37,0),.144)
make_camera('D25 | Raking audit camera',(.0002,-.032,.028),(-.32,-.22,.012),.144)
def area(name, xyz, energy, size):
    d=bpy.data.lights.new(name,'AREA');d.shape='DISK';d.energy=energy;d.size=size
    o=bpy.data.objects.new(name,d);lights.objects.link(o);o.location=xyz
    o.rotation_euler=(Vector((.0002,-.033,.028))-o.location).to_track_quat('-Z','Y').to_euler()
for nm,pos,watts,diam in [('Window',(-.22,-.25,.25),4,.23),('Fill',(.23,-.16,.08),1.35,.22),('Edge',(.17,.08,.25),1.7,.14)]:
    area('D25 | '+nm,pos,watts,diam)
whole.render.engine='CYCLES';whole.cycles.device='CPU';whole.cycles.samples=36;whole.cycles.seed=23;whole.cycles.use_denoising=False
whole.cycles.max_bounces=12;whole.cycles.transmission_bounces=10;whole.cycles.transparent_max_bounces=12
whole.render.resolution_x=720;whole.render.resolution_y=740;whole.render.resolution_percentage=100
whole.render.film_transparent=False;whole.render.use_compositing=False;whole.render.use_sequencer=False
whole.view_settings.view_transform='AgX';whole.view_settings.look='None';whole.view_settings.exposure=0
world=bpy.data.worlds.new('D25 | plain daylight');world.use_nodes=True;whole.world=world
bg=world.node_tree.nodes.get('Background');bg.inputs[0].default_value=(.20,.20,.20,1);bg.inputs[1].default_value=.34
clay=bpy.data.materials.new('D25 | geometric clay');clay.diffuse_color=(.42,.42,.42,1);clay.use_nodes=True
bsdf=clay.node_tree.nodes.get('Principled BSDF');bsdf.inputs['Base Color'].default_value=(.42,.42,.42,1);bsdf.inputs['Roughness'].default_value=.64;bsdf.inputs['Specular IOR Level'].default_value=.18
day=whole.view_layers[0];day.name='Daylight | optical, no cosmetics'
gray=whole.view_layers.new('Clay | shape only');gray.material_override=clay;gray.use=False
if optional:
    with_hair=whole.view_layers.new('Daylight | legacy hair witness')
    with_hair.use=False
for v in (day,gray):
    if optional:v.layer_collection.children[optional.name].exclude=True
if a.material_module:
    if not a.certified_closed_shells:raise RuntimeError('Frozen verified corneal topology and nesting are required.')
    bpy.context.window.scene=whole;bpy.context.view_layer.update()
    spec=importlib.util.spec_from_file_location('d25_optics',str(a.material_module.resolve()))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.apply_f_materials(whole,prefix='Head ',settings={'sclera_gray':.44},certified_shells=True)
    whole['minimum optical scope']='Native closed lens with measured thickness and a shadow-ray sampling approximation, not complete physiological optics.'
for sc in bpy.data.scenes:sc.render.filepath='//render.png'
for screen in bpy.data.screens:
    for area in screen.areas:
        for sp in area.spaces:
            if sp.type=='FILE_BROWSER' and sp.params:
                sp.params.directory=b''
if bpy.data.images or bpy.data.libraries or bpy.data.texts or bpy.utils.blend_paths():
    raise RuntimeError('No real media, files, scripts or external libraries are allowed in the publication scene.')
bpy.context.window.scene=base
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(out),relative_remap=True,compress=True)
