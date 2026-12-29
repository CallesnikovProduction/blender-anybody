"""Blender -b --disable-autoexec <character-geometry.blend or anatomy_D.blend> -P render_neutral.py -- <folder>.
Actual controlled CPU renders. B/C and optional D always use B's lights/material overrides and exact camera matrices."""
import bpy,sys,json
from pathlib import Path
out=Path(sys.argv[sys.argv.index('--')+1]);out.mkdir(exist_ok=True)
base=next(s for s in bpy.data.scenes if s.name.startswith('01 |'))
scene_set={k:next((s for s in bpy.data.scenes if s.name.startswith(num)),None) for k,num in [('B','01 |'),('C','06 |'),('D','07 |')]}
names=['front','three-quarter-left','three-quarter-right','profile-left','profile-right','low-left']
bpy.context.preferences.filepaths.save_version=0
bg=bpy.data.worlds.new('D23 inspection background');bg.use_nodes=True;bg.node_tree.nodes.get('Background').inputs[0].default_value=(.105,.108,.115,1);bg.node_tree.nodes.get('Background').inputs[1].default_value=.60
shade=bpy.data.materials.new('D23 inspection clay');shade.use_nodes=True;p=shade.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(.48,.46,.43,1);p.inputs['Roughness'].default_value=.76;p.inputs['Specular IOR Level'].default_value=.23
observed={}
for label,s in scene_set.items():
 if s is None:continue
 bpy.context.window.scene=s
 s.render.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=20;s.cycles.use_denoising=False;s.cycles.use_preview_denoising=False;s.render.resolution_x=544;s.render.resolution_y=544
 s.render.resolution_percentage=100;s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB'
 s.render.film_transparent=False;s.render.use_multiview=False;s.render.use_compositing=False;s.render.use_sequencer=False;s.render.use_stamp=False
 s.world=bg;s.view_settings.view_transform='AgX';s.view_settings.look='None';s.view_settings.exposure=0.;s.view_settings.gamma=1.
 used={o.name:list(map(list,o.matrix_world)) for o in s.objects if o.type=='CAMERA' and o.name in names};observed[label]={'cameras':used,'light_poses':[(o.name,list(map(list,o.matrix_world))) for o in s.objects if o.type=='LIGHT']}
 assert (not observed.get('B')) or used==observed['B']['cameras']
 layer=next((x for x in s.view_layers if 'Geometry' in x.name),s.view_layers[0]);print(label,[x.name for x in s.view_layers],layer.name)
 for x in s.view_layers:x.use=x==layer
 layer.material_override=shade
 for nm in names:
  o=s.objects.get(nm); assert o
  path=out/f'{label}-{nm}.png'
  if path.exists():continue
  s.camera=o;s.render.filepath=str(path.resolve());bpy.ops.render.render(write_still=True)
(out/'comparability.json').write_text(json.dumps(observed,indent=2))
