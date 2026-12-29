"""D23-S0, four controlled native Blender macros; SHAs/parameters captured.
blender -b --disable-autoexec -t 2 character-geometry.blend --python-exit-code 1 --python macro.py -- /path/to/outputs
No sources, external assets, or .blend writes. Rendering edits live in memory only."""
import bpy
import hashlib
import json
import sys
from pathlib import Path
from mathutils import Vector

def matrix(obj):
    return [list(row) for row in obj.matrix_world]

def light_info(obj):
    d = obj.data
    return dict(matrix=matrix(obj), type=d.type, power_w=d.energy, shape=d.shape, size_m=d.size)

def render(s, output, name):
    s.render.filepath = str(output / f"{name}.png")
    bpy.ops.render.render(scene=s.name, write_still=True)

def main(output):
    sha = hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest()
    if sha != 'c2485c966f17363ceb10e8987a793cbf0b92e5a020c1f239daba90ef9621f5a0':
        raise ValueError(f'Unexpected character baseline SHA256 {sha}')
    s = bpy.data.scenes['05 | DAY-2-2 • appearance']
    bpy.context.window.scene = s
    lights = [o for o in s.objects if o.type == 'LIGHT']
    data = bpy.data.cameras.new('D23S0 temporary diagnostic')
    cam = bpy.data.objects.new(data.name, data)
    s.collection.objects.link(cam)
    s.camera = cam
    c = Vector((0.0002, -.040, .0285))
    cam.location = c + Vector((0, -.300, 0))
    cam.rotation_euler = (c - cam.location).to_track_quat('-Z', 'Y').to_euler()
    data.type = 'ORTHO'
    data.ortho_scale = .107
    data.clip_start = .001
    data.clip_end = 3
    data.dof.use_dof = False
    s.render.engine = 'CYCLES'
    s.cycles.device = 'CPU'
    s.cycles.samples = 18
    s.cycles.use_denoising = False
    s.cycles.seed = 11
    s.render.resolution_x = 920
    s.render.resolution_y = 345
    s.render.resolution_percentage = 100
    s.render.pixel_aspect_x = s.render.pixel_aspect_y = 1
    s.render.image_settings.file_format = 'PNG'
    s.render.image_settings.color_mode = 'RGB'
    s.render.use_border = False
    s.render.film_transparent = False
    s.use_nodes = False
    s.render.use_sequencer = False
    bpy.context.view_layer.update()
    info = dict(sha256=sha, blender=bpy.app.version_string, scene=s.name, camera_matrix=matrix(cam),
                projection='ORTHO', width_m=data.ortho_scale, resolution=[920,345], samples=s.cycles.samples,
                view=dict(transform=s.view_settings.view_transform, look=s.view_settings.look, exposure=s.view_settings.exposure),
                baseline_lights={o.name:light_info(o) for o in lights}, eyes={})
    neutral_rgb = (.35,.35,.35,1)
    info['clay_definition'] = 'Eyes only, color input replaced by uniform linear RGB (0.35, 0.35, 0.35); BSDF, geometry, rest of scene identical'
    for mode in ('soft','side'):
        temporary_light = None
        if mode == 'side':
            for o in lights: o.hide_render = True
            ld = bpy.data.lights.new('D23S0 lateral window','AREA')
            temporary_light = bpy.data.objects.new(ld.name,ld)
            s.collection.objects.link(temporary_light)
            temporary_light.location = c + Vector((-.14,-.12,.095))
            temporary_light.rotation_euler = (c-temporary_light.location).to_track_quat('-Z','Y').to_euler()
            ld.shape = 'DISK'
            ld.energy = 5
            ld.size = .052
            bpy.context.view_layer.update()
            info['side_light'] = light_info(temporary_light)
        render(s, output, f'{mode}-01-original')
        restoration = []
        for o in s.objects:
            if not o.name.startswith('Eye aperture and iris'): continue
            slot = o.material_slots[0]
            m = slot.material
            restoration.append((slot,m))
            copy = m.copy()
            slot.material = copy
            shader = next(n for n in copy.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
            color = shader.inputs['Base Color']
            assert color.is_linked and color.links[0].from_node.type == 'VERTEX_COLOR'
            copy.node_tree.links.remove(color.links[0])
            color.default_value = neutral_rgb
            info['eyes'][o.name] = dict(material=m.name, verts=len(o.data.vertices), faces=len(o.data.polygons),
                roughness=shader.inputs['Roughness'].default_value, transmission=shader.inputs['Transmission Weight'].default_value)
        render(s, output, f'{mode}-02-eye-clay')
        for slot, original in restoration: slot.material = original
    (output/'macro.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')

if '--' not in sys.argv or len(sys.argv[sys.argv.index('--')+1:]) != 1:
    raise SystemExit('Pass an explicit output directory after --')
output = Path(sys.argv[-1]).resolve()
output.mkdir(parents=True,exist_ok=True)
main(output)
