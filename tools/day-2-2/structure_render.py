"""Standalone evidence: four states, same inherited camera. Never mutate the source file."""
import bpy,sys,math
from pathlib import Path
from mathutils import Vector
args=sys.argv[sys.argv.index('--')+1:]
out=Path(args[0]).resolve();out.mkdir(parents=True,exist_ok=True)
mode=args[1]; s=bpy.context.scene
if mode.startswith('guide'):
    s=next((x for x in bpy.data.scenes if x.name.startswith('04 | HEAD_GUIDES')),None)
    if s is None:raise ValueError('Guides require the integrated scene, not the source D2B')
elif (o:=next((x for x in bpy.data.scenes if x.name.startswith('03 | ORIGINAL D2B')),None)) is not None:s=o
bpy.context.window.scene=s
cname={'guide-front':'front','guide-profile':'profile-right'}.get(mode,'three-quarter-left')
s.camera=s.objects[cname];s.render.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=20;s.cycles.use_denoising=False
s.render.resolution_x=490;s.render.resolution_y=566;s.render.resolution_percentage=100;s.render.film_transparent=False;s.render.threads_mode='FIXED';s.render.threads=2
for i,layer in enumerate(s.view_layers):layer.use=(i==0)
gray=bpy.data.materials.new('CONTROL • clay');gray.diffuse_color=(.42,.42,.42,1);gray.use_nodes=True
p=gray.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(.42,.42,.42,1);p.inputs['Roughness'].default_value=.84
base_names=['ChippaFaceFit','GenericCraniumClosure','GenericNeckShoulderWitness']
def native():
    for o in list(s.objects):
        if o.type not in ('MESH','CURVES','CURVE','EMPTY'):continue
        if mode=='portrait':continue
        if o.name not in base_names and not o.name.startswith('Eye aperture and iris'):o.hide_render=True
        if o.name in base_names or o.name.startswith('Eye aperture and iris'):
            o.hide_render=False; m=o.data.materials
            for i in range(len(m)):m[i]=gray
def wires():
    colors=[(.021,.11,.13,1),(.34,.046,.006,1),(.028,.13,.25,1)]
    for name,color in zip(base_names,colors):
        base=s.objects.get(name)
        if not base: continue
        overlay=base.copy();overlay.data=base.data.copy();s.collection.objects.link(overlay)
        mat=gray.copy();mat.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=color
        overlay.data.materials.clear();overlay.data.materials.append(mat)
        mod=overlay.modifiers.new('Physical wire overlay','WIREFRAME');mod.thickness=.00027;mod.use_even_offset=True;mod.offset=1.0;mod.use_replace=True
if not mode.startswith('guide'):native()
if mode=='wire':wires()
s.render.filepath=str(out/(mode+'.png'))
bpy.ops.render.render(write_still=True,layer=s.view_layers[0].name)
