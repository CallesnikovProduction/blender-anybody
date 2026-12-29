"""Add optional geometric contact sections to an existing E scene on a new local copy.
Blender: -b --factory-startup --disable-autoexec --python add_orbit_section_scene.py -- E.blend OUT.blend
"""
import bpy
import sys
import argparse
from pathlib import Path
from mathutils import Vector

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('source',type=Path);p.add_argument('output',type=Path)
p.add_argument('--face',default='E24 | FaceFit and folded lid margins')
p.add_argument('--eyes',nargs=2,default=['E24 | Optical shell R','E24 | Optical shell L'])
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src,out=a.source.resolve(),a.output.resolve()
if src==out or out.exists():raise ValueError('Refuse to replace an input.')
bpy.ops.wm.open_mainfile(filepath=str(src),load_ui=False,use_scripts=False)
base=next(s for s in bpy.data.scenes if s.name.startswith('01 |')); e=next(s for s in bpy.data.scenes if s.name.startswith('08 |'))
bpy.context.window.scene=e;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get()
if bpy.data.images or bpy.data.libraries or bpy.data.texts or bpy.utils.blend_paths():raise RuntimeError('No media, linked libraries, or external resources may enter the asset.')
outline=bpy.data.collections.new('DAY-2-4_SECTIONS | optional model cuts')
e.collection.children.link(outline)
def info(o):
    eo=o.evaluated_get(deps);mesh=eo.to_mesh()
    try:
        vs=[eo.matrix_world@v.co for v in mesh.vertices];mesh.calc_loop_triangles()
        return vs,[tuple(t.vertices) for t in mesh.loop_triangles]
    finally:eo.to_mesh_clear()
geometry={n:info(e.objects[n]) for n in [a.face,*a.eyes]}
def material(name,col):
    m=bpy.data.materials.new(name);m.diffuse_color=col;m.use_nodes=True;m.node_tree.nodes.clear()
    sh=m.node_tree.nodes.new('ShaderNodeEmission');sh.inputs['Color'].default_value=col
    out=m.node_tree.nodes.new('ShaderNodeOutputMaterial');m.node_tree.links.new(sh.outputs['Emission'],out.inputs['Surface'])
    return m
mat_skin=material('E24 sketch | skin / lid margins',(.94,.48,.20,1))
mat_eye=material('E24 sketch | optical shell',(.06,.68,.74,1))
def guide(name,geometry,axis,x,mat,radius):
    c=bpy.data.curves.new(name,'CURVE');c.dimensions='3D';c.resolution_u=1;c.bevel_depth=radius;c.bevel_resolution=1;c.materials.append(mat)
    verts,tris=geometry
    for t in tris:
        segment=[];pts=[verts[q] for q in t]
        for a,b in zip(pts,pts[1:]+pts[:1]):
            p,q=a[axis]-x,b[axis]-x
            if p*q<0 and abs(q-p)>1e-14:
                segment.append(a+(b-a)*p/(p-q))
        if len(segment)!=2:continue
        middle=(segment[0]+segment[1])*.5
        if not (-.066<=middle.y<=.025 and -.020<=middle.z<=.071 and abs(middle.x)<.072):continue
        sp=c.splines.new('POLY');sp.points.add(1)
        for point,co in zip(sp.points,segment):
            point.co=(*co,1)
    o=bpy.data.objects.new(name,c);outline.objects.link(o);o.show_in_front=True;o.color=mat.diffuse_color
    o['definition']='Exact geometric cut on the model, not an observed measurement of the subject.'
for idx,(axis,x) in enumerate([(0,-.0327),(0,.0319),(2,.0265)],1):
    for j,(n,data) in enumerate(geometry.items()):
        if axis==0 and j and ((x<0 and j!=1) or (x>0 and j!=2)):continue
        mat=mat_skin if not j else mat_eye
        guide(f'E24 | Section {idx} • '+('skin / lid' if not j else ('eye X−' if j==1 else 'eye X+')),data,axis,x,mat,.00019)
e.view_layers[0].layer_collection.children[outline.name].exclude=True
detail=bpy.data.scenes.new('09 | E • Orbital interface sections')
detail.collection.children.link(outline)
detail.world=bpy.data.worlds.new('E24 section grey');detail.world.use_nodes=True
bg=detail.world.node_tree.nodes.get('Background');bg.inputs[0].default_value=(.084,.089,.092,1);bg.inputs[1].default_value=.65
data=bpy.data.cameras.new('E24 sections camera');cam=bpy.data.objects.new(data.name,data);detail.collection.objects.link(cam);detail.camera=cam
target=Vector((.0002,-.032,.028));cam.location=target+Vector((.42,-.45,.31));cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
data.type='ORTHO';data.ortho_scale=.145;data.clip_start=.001;data.clip_end=8.
detail.render.engine='CYCLES';detail.cycles.device='CPU';detail.cycles.samples=16;detail.cycles.use_denoising=False;detail.cycles.seed=23
detail.render.resolution_x=740;detail.render.resolution_y=480;detail.render.resolution_percentage=100
detail.unit_settings.system='METRIC';detail.unit_settings.scale_length=1
for s in bpy.data.scenes:s.render.filepath='//render.png'
for screen in bpy.data.screens:
    for area in screen.areas:
        for sp in area.spaces:
            if sp.type=='FILE_BROWSER' and sp.params:sp.params.directory=b''
bpy.context.window.scene=base
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(out),relative_remap=True,compress=True)
