"""D24-S0: shader-only diagnostic for immutable baseline or an explicit frozen E.
Run: blender -b --disable-autoexec -t 2 input.blend --python-exit-code 1 \
     --python eye_shader_probe.py -- targets.json /private/output
No source-file save, transforms, UV changes or mesh changes; no refs are read.
Other code can import validate_targets, apply_shader, restore_materials.
"""
import argparse
from array import array
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import bpy
from mathutils import Vector

ROLES = {'colored_insert', 'colored_globe', 'projected_globe', 'sclera', 'iris', 'pupil', 'cornea'}
MODES = ('original', 'clay', 'neutral_satin', 'neutral_glossier')
COLORS = {'sclera': .52, 'iris': .14, 'pupil': .025}
SOFT = {'offset':(-.08,-.32,.19),'watts':10.0,'size':.24}
RAKE = {'offset':(.23,-.15,.095),'watts':5.5,'size':.07}
FILL = {'offset':(-.07,-.24,.015),'watts':2.8,'size':.20}

def digest(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def topology(obj):
    m = obj.data
    incidence = Counter()
    orientation = Counter()
    for poly in m.polygons:
        row = tuple(poly.vertices)
        for a,b in zip(row, row[1:]+row[:1]):
            e = tuple(sorted((a,b)))
            incidence[e] += 1
            orientation[e] += 1 if a < b else -1
    return {'vertex_count':len(m.vertices),'face_count':len(m.polygons),
            'open_edges':sum(x==1 for x in incidence.values()),
            'other_incidence':sum(x!=1 and x!=2 for x in incidence.values()),
            'inconsistent_pair_winding':sum(orientation[e]!=0 for e,v in incidence.items() if v==2),
            'polygon_material_counts':dict(Counter(p.material_index for p in m.polygons))}

def validate_targets(scene, rows):
    if not rows: raise ValueError('List explicit target object names and occupied slots in targets JSON')
    out = []
    used = set()
    for row in rows:
        role = row['role']
        obj = scene.objects.get(row['object'])
        idx = row['slot']
        if role not in ROLES or obj is None or obj.type != 'MESH' or not isinstance(idx,int) or idx < 0:
            raise ValueError(f'Unsupported target: {row}')
        if obj.hide_render: raise ValueError(f'Target not renderable: {obj.name}')
        if (obj.name,idx) in used: raise ValueError(f'Duplicate slot target: {row}')
        used.add((obj.name,idx))
        if idx>=len(obj.material_slots) or not any(p.material_index==idx for p in obj.data.polygons):
            raise ValueError(f'Slot absent or unused: {row}')
        initial = obj.material_slots[idx].material
        if initial is None or ('expected_material' in row and initial.name!=row['expected_material']):
            raise ValueError(f'Unexpected slot material: {obj.name}: {idx} (actual: {initial})')
        if role in {'colored_insert','colored_globe'}:
            color = obj.data.color_attributes.get(row.get('attribute','Color'))
            if color is None or color.domain not in ('POINT','CORNER'):
                raise ValueError(f'Expected an explicit mesh color attribute: {row}')
        if role == 'projected_globe':
            uv = obj.data.uv_layers.get(row['optic_uv'])
            if uv is None or not 0.020 < float(row['metres_per_full_uv']) < .050:
                raise ValueError(f'Projection needs agreed metric UV: {row}')
            if not 0 < float(row['pupil_radius_mm']) < float(row['iris_radius_mm']) < 10:
                raise ValueError(f'Unexpected model-only pigment proxy radii: {row}')
            if row.get('axis_uv',[.5,.5]) != [.5,.5]:
                raise ValueError('The authored optic centre is fixed; this probe must not redirect gaze')
        if role == 'cornea':
            t = topology(obj)
            if (t['open_edges'] or t['other_incidence'] or t['inconsistent_pair_winding']
                or len(t['polygon_material_counts'])!=1 or not row.get('anatomy_validated_closed_shell',False)
                or len(obj.modifiers)!=0):
                raise ValueError('Refractive test requires Anatomy-certified, separate closed unmodified cornea; no glass on inserts')
        out.append((obj,idx,row))
    return out

def geometry_stamp(obj):
    mesh = obj.data
    h = hashlib.sha256()
    h.update(array('d',[x for row in obj.matrix_world for x in row]).tobytes())
    for name in ('location','rotation_euler','scale'):
        h.update(array('d',getattr(obj,name)).tobytes())
    co = array('f',[0])*(3*len(mesh.vertices))
    mesh.vertices.foreach_get('co',co)
    h.update(co.tobytes())
    for p in mesh.polygons:
        h.update(array('i',[len(p.vertices),p.material_index,int(p.use_smooth),*p.vertices]).tobytes())
    for uv in mesh.uv_layers:
        a = array('f',[0])*(2*len(uv.data)); uv.data.foreach_get('uv',a)
        h.update(uv.name.encode()); h.update(a.tobytes())
    for color in mesh.color_attributes:
        a = array('f',[0])*(4*len(color.data)); color.data.foreach_get('color',a)
        h.update(color.name.encode()); h.update(a.tobytes())
    return h.hexdigest()

def assign_radial_projector(nodes,links,bsdf,row):
    uv = nodes.new('ShaderNodeUVMap')
    uv.uv_map = row['optic_uv']
    uv.location = (-880,80)
    distance = nodes.new('ShaderNodeVectorMath')
    distance.operation = 'DISTANCE'
    distance.inputs[1].default_value = (.5,.5,0)
    distance.location = (-700,80)
    links.new(uv.outputs['UV'],distance.inputs[0])
    def mask(mm,blur,y):
        r = (mm/1000)/row['metres_per_full_uv']
        bw = (blur/1000)/row['metres_per_full_uv']
        m = nodes.new('ShaderNodeMapRange')
        m.interpolation_type='SMOOTHSTEP'; m.clamp=True
        m.inputs['From Min'].default_value=r-bw*.5
        m.inputs['From Max'].default_value=r+bw*.5
        m.inputs['To Min'].default_value=1
        m.inputs['To Max'].default_value=0
        m.location = (-550,y)
        links.new(distance.outputs['Value'],m.inputs['Value'])
        return m.outputs['Result']
    iris = mask(row['iris_radius_mm'],.60,90)
    pupil = mask(row['pupil_radius_mm'],.38,-230)
    mix1 = nodes.new('ShaderNodeMixRGB')
    mix1.location=(-330,90)
    mix1.inputs[1].default_value = (.52,.52,.52,1)
    mix1.inputs[2].default_value = (.14,.14,.14,1)
    links.new(iris,mix1.inputs[0])
    mix2 = nodes.new('ShaderNodeMixRGB')
    mix2.location=(-160,90)
    mix2.inputs[2].default_value = (.025,.025,.025,1)
    links.new(pupil,mix2.inputs[0])
    links.new(mix1.outputs['Color'],mix2.inputs[1])
    links.new(mix2.outputs['Color'],bsdf.inputs['Base Color'])

def new_probe_material(role, variant, row):
    if variant not in MODES[1:]: raise ValueError(variant)
    mat = bpy.data.materials.new(f'D24 probe | {variant} | {role}')
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    out = nodes.new('ShaderNodeOutputMaterial')
    out.location.x = 280
    if role == 'cornea' and variant == 'clay':
        # Transparent witness only. The clay eye checks *underlying contact*,
        # not intersection/shape of a refractive shell (inspect separately).
        bsdf = nodes.new('ShaderNodeBsdfTransparent')
    elif variant == 'clay':
        bsdf = nodes.new('ShaderNodeBsdfDiffuse')
        bsdf.inputs['Color'].default_value = (.39,.39,.39,1)
        bsdf.inputs['Roughness'].default_value = .1
    else:
        bsdf = nodes.new('ShaderNodeBsdfPrincipled')
        rough = .42 if variant == 'neutral_satin' else .31
        if role in ('iris','pupil'): rough = .47
        if role == 'cornea':
            rough = .10 if variant == 'neutral_satin' else .065
            bsdf.inputs['Transmission Weight'].default_value = 1
            bsdf.inputs['IOR'].default_value = 1.376
            bsdf.inputs['Base Color'].default_value = (1,1,1,1)
        else:
            bsdf.inputs['IOR'].default_value = 1.38
            c = COLORS.get(role,.48)
            bsdf.inputs['Base Color'].default_value = (c,c,c,1)
            if role in ('colored_insert','colored_globe'):
                attr = nodes.new('ShaderNodeVertexColor'); attr.layer_name = row.get('attribute','Color')
                attr.location.x = -520
                bw = nodes.new('ShaderNodeRGBToBW'); bw.location.x = -280
                links.new(attr.outputs['Color'],bw.inputs['Color'])
                links.new(bw.outputs['Val'],bsdf.inputs['Base Color'])
            if role == 'projected_globe':
                assign_radial_projector(nodes,links,bsdf,row)
        bsdf.inputs['Roughness'].default_value = rough
    links.new(bsdf.outputs[0],out.inputs['Surface'])
    return mat

def apply_shader(targets, variant):
    if variant == 'original': return []
    restore = []
    mats = {}
    try:
        for obj,idx,row in targets:
            role = row['role']
            key = (role, row.get('attribute','Color'),row.get('optic_uv'),
                   row.get('metres_per_full_uv'),row.get('pupil_radius_mm'),row.get('iris_radius_mm'))
            if key not in mats: mats[key] = new_probe_material(role,variant,row)
            slot = obj.material_slots[idx]
            restore.append((obj,idx,slot.link,slot.material))
            slot.link = 'OBJECT'
            slot.material = mats[key]
    except Exception:
        restore_materials(restore)
        raise
    return restore

def restore_materials(restore):
    for obj,idx,link,material in reversed(restore):
        slot = obj.material_slots[idx]
        # Never write an original DATA slot: reversibly clear only override.
        if link == 'DATA':
            slot.material = None
            slot.link = 'DATA'
            if slot.material != material: raise RuntimeError(f'Unexpected DATA slot mutation for {obj.name}')
        else:
            slot.material = material

def add_window(scene, center, name, config):
    ld = bpy.data.lights.new(name,'AREA')
    o = bpy.data.objects.new(name,ld)
    scene.collection.objects.link(o)
    o.location = center+Vector(config['offset'])
    o.rotation_euler = (center-o.location).to_track_quat('-Z','Y').to_euler()
    ld.shape = 'DISK'
    ld.size = config['size']
    ld.energy = config['watts']
    return o

def render(config, output):
    expected = config['input_sha256']
    got = digest(bpy.data.filepath)
    if got != expected: raise ValueError(f'Expected baseline {expected}, found {got}')
    s = bpy.data.scenes[config['scene']]
    bpy.context.window.scene = s
    previous_overrides = {layer.name: getattr(layer.material_override,'name',None) for layer in s.view_layers}
    # Honour slot-level eye diagnostics instead of an inherited global clay.
    # All actual face/skin slots remain untouched.
    for layer in s.view_layers: layer.material_override = None
    targets = validate_targets(s,config['targets'])
    objects = {o.name:o for o,_,_ in targets}
    phase = config['phase']
    if not isinstance(phase,str) or not phase.replace('-','').isalnum(): raise ValueError('Unsafe output prefix')
    vpaths = config.get('variants',MODES)
    if len(set(vpaths)) != len(vpaths) or any(v not in MODES for v in vpaths): raise ValueError('Unknown/duplicate variant')
    center = Vector(config.get('camera_target',[.0002,-.04,.0285]))
    camb = bpy.data.cameras.new('D24 S0 diagnostic camera')
    cam = bpy.data.objects.new(camb.name,camb)
    s.collection.objects.link(cam)
    cam.location = center+Vector(config.get('camera_offset',[0,-.30,0]))
    cam.rotation_euler = (center-cam.location).to_track_quat('-Z','Y').to_euler()
    camb.type = 'ORTHO'; camb.ortho_scale = config.get('camera_width_m',.104)
    camb.clip_start = .001; camb.clip_end = 3; camb.dof.use_dof = False
    s.camera = cam
    for ob in s.objects:
        if ob.type=='LIGHT': ob.hide_render=True
    world = bpy.data.worlds.new('D24 S0 neutral environment')
    world.use_nodes = True
    world.node_tree.nodes['Background'].inputs['Color'].default_value = (.45,.45,.45,1)
    world.node_tree.nodes['Background'].inputs['Strength'].default_value = .15
    s.world = world
    fill = add_window(s,center,'D24 S0 fill',FILL)
    key1 = add_window(s,center,'D24 S0 broad key',SOFT)
    key2 = add_window(s,center,'D24 S0 raking key',RAKE)
    s.render.engine = 'CYCLES'
    s.cycles.device = 'CPU'; s.cycles.samples = config.get('samples',18)
    s.cycles.use_denoising = False; s.cycles.seed = 13
    s.render.resolution_x,s.render.resolution_y=config.get('resolution',[900,348])
    s.render.resolution_percentage=100
    s.render.pixel_aspect_x=s.render.pixel_aspect_y=1
    s.render.image_settings.file_format='PNG'; s.render.image_settings.color_mode='RGB'
    s.render.use_border=False; s.render.film_transparent=False; s.use_nodes=False; s.render.use_sequencer=False
    s.view_settings.view_transform = 'AgX'; s.view_settings.look = 'None'
    s.view_settings.exposure = 0; s.view_settings.gamma = 1
    bpy.context.view_layer.update()
    before = {name:geometry_stamp(o) for name,o in objects.items()}
    manifest = dict(shader_probe="D24-S0",blender=bpy.app.version_string,config=config,input_sha256=got,
        topology={name:topology(o) for name,o in objects.items()},geometry_before=before,
        camera_matrix=[list(row) for row in cam.matrix_world], camera_width_m=camb.ortho_scale,
        resolution=[s.render.resolution_x,s.render.resolution_y], samples=s.cycles.samples,
        lights={'soft':SOFT,'rake':RAKE,'fill_both':FILL,'world':{'color_linear':.45,'strength':.15}},
        transform='AgX neutral', previous_global_material_overrides=previous_overrides, outputs=[])
    for mode in ('soft','rake'):
        key1.hide_render = mode!='soft'; key2.hide_render = mode!='rake'
        for variant in vpaths:
            old = apply_shader(targets,variant)
            try:
                assert before=={name:geometry_stamp(o) for name,o in objects.items()}, 'Geometry/paint changed'
                fname=f'{phase}-{mode}-{variant}.png'
                s.render.filepath=str(output/fname)
                bpy.ops.render.render(scene=s.name,write_still=True)
                manifest['outputs'].append(fname)
            finally:
                restore_materials(old)
    assert got==digest(bpy.data.filepath)
    (output/f'{phase}-shader-probe.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config_json',type=Path)
    parser.add_argument('output_dir',type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    args.output_dir.mkdir(parents=True,exist_ok=True)
    render(json.loads(args.config_json.read_text()),args.output_dir.resolve())

if __name__=='__main__': main()
