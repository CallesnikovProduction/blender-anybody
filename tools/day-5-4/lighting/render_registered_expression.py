"""Model-only diagnostic orbit fixture. Blender background 4.3.2. No .blend writes.
Apply explicit object allowlist, render gray and native (no makeup), and export immutable camera/light fingerprints.
"""
import argparse, sys, json, math, hashlib
from pathlib import Path
import bpy
from mathutils import Vector, Matrix
from bpy_extras.object_utils import world_to_camera_view

def parse():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--presets',type=Path,required=True)
    sc=p.add_mutually_exclusive_group(required=True)
    sc.add_argument('--scene-index',type=int)
    sc.add_argument('--scene')
    p.add_argument('--face',required=True)
    p.add_argument('--head',nargs='*',default=[],help='optional cranial/neck or lid structural meshes in clay and native')
    p.add_argument('--eye',nargs='+',required=True,help='opaque eye bodies and/or old aperture inserts in gray and native')
    p.add_argument('--optical',nargs='*',default=[],help='transparent cornea/tear outer shell: preserve native optics; omit in gray clay and native-material bypass')
    p.add_argument('--clay-eye-active-slots',type=Path,help='JSON object mapping explicit eye role names to active material slot indices for neutral gray; other existing slots retain native material')
    p.add_argument('--takes',nargs='+',help='specific IDs to run; parameters remain frozen')
    p.add_argument('--groom',nargs='*',default=[],help='exact visible mesh/curve/curves names for dressed native only')
    p.add_argument('--source-view-layer',default='Daylight | dressed study',help='explicit source-scene view layer used for evaluation')
    p.add_argument('--expected-sha',required=True,help='SHA-256 of read-only source blend')
    p.add_argument('--shape',action='append',default=[],help='Render-only original face shape-key NAME=VALUE; keep immutable input')
    return p.parse_args(sys.argv[sys.argv.index('--')+1:])

def compact(data):
    return json.dumps(data,sort_keys=True,separators=(',',':'),ensure_ascii=False)

def resolve(a):
    if a.scene:
        s=bpy.data.scenes.get(a.scene)
        if not s: raise ValueError(f'No such scene: {a.scene}')
        return s
    found=[s for s in bpy.data.scenes if s.name.startswith(f'{a.scene_index:02d} |')]
    if len(found)!=1: raise ValueError(f'Select unique numbered scene, found: {[s.name for s in found]}')
    return found[0]

def mk_clay(role,style):
    material=bpy.data.materials.new('D29 fixture clay '+role)
    material.use_nodes=True
    shader=material.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value=(*style['base'],1.)
    shader.inputs['Roughness'].default_value=style['rough']
    shader.inputs['Specular IOR Level'].default_value=style['spec']
    return material

def main():
    a=parse(); a.out=a.out.resolve(); a.out.mkdir(parents=True,exist_ok=True)
    if a.out==Path(bpy.data.filepath).resolve(): raise ValueError('invalid output')
    source=Path(bpy.data.filepath)
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if digest.lower()!=a.expected_sha.lower(): raise ValueError('Input SHA mismatch')
    preset_bytes=a.presets.read_bytes();p=json.loads(preset_bytes); original=resolve(a)
    if p['schema']!='portrait-render-v2': raise ValueError('Wrong fixture schema')
    if a.takes and (set(a.takes)-{q[0] for q in p['takes']}): raise ValueError('Unknown take ID')
    bucket={'head':[a.face,*a.head],'eye':a.eye,'optical':a.optical,'groom':a.groom}
    selective_clay={} if a.clay_eye_active_slots is None else json.loads(a.clay_eye_active_slots.read_text())
    if not isinstance(selective_clay,dict) or set(selective_clay)-set(a.eye):raise ValueError('Selective clay roles must be explicit eye objects')
    for n,slots in selective_clay.items():
        if not isinstance(slots,list) or not slots or not all(type(q) is int and q>=0 for q in slots) or len(set(slots))!=len(slots):
            raise ValueError('Invalid active slot set '+n)
        if n not in original.objects or max(slots)>=len(original.objects[n].material_slots):
            raise ValueError('Missing active material slot '+n)
    names=[n for ll in bucket.values() for n in ll]
    if len(set(names))!=len(names): raise ValueError('Object roles cannot overlap')
    for role,group in bucket.items():
        for n in group:
            allowed={'MESH','CURVE','CURVES'} if role=='groom' else {'MESH'}
            if n not in original.objects or original.objects[n].type not in allowed:
                raise ValueError(f'Not a supported {role} object in scene {original.name}: {n}')
    bpy.context.window.scene=original
    if a.source_view_layer not in original.view_layers: raise ValueError('Requested source view layer absent')
    bpy.context.window.view_layer=original.view_layers[a.source_view_layer]
    bpy.context.view_layer.update()
    overrides={}
    face=original.objects[a.face]
    for spec in a.shape:
        key,value=spec.rsplit('=',1); value=float(value)
        if key in overrides or not 0<=value<=1 or not face.data.shape_keys or key not in face.data.shape_keys.key_blocks: raise ValueError('Unknown, duplicate, or invalid override')
        face.data.shape_keys.key_blocks[key].value=value; overrides[key]=value
    bpy.context.view_layer.update()
    source_deps=bpy.context.evaluated_depsgraph_get()
    if bpy.context.scene != original or bpy.context.view_layer.name != a.source_view_layer or source_deps.scene != original or source_deps.view_layer.name != a.source_view_layer: raise RuntimeError('Inactive source scene/depsgraph')
    source_context={'scene':source_deps.scene.name,'view_layer':source_deps.view_layer.name,'evaluated_role_count':len(names)}
    for n in a.eye+a.optical:
        if original.objects[n].hide_render: raise ValueError('Inactive optical role must not be force-enabled: '+n)
    fixture=bpy.data.scenes.new('D29 transient diagnostic')
    fixture.unit_settings.system=original.unit_settings.system
    fixture.unit_settings.scale_length=original.unit_settings.scale_length
    clones={}
    clone_active_slots={}
    # Capture evaluated vertices/transforms within source scene, copy live material slots. No input geometry writes.
    for role, group in bucket.items():
        clones[role]=[]
        for n in group:
            obj=original.objects[n]
            o=obj.evaluated_get(source_deps)
            if obj.type in {'CURVES','CURVE'}:
                # Retain native fibre/radius and shading semantics. Dependency-bound evaluated
                # grooming nodes must be frozen by the author rather than silently dropped.
                if len(obj.modifiers) or obj.animation_data:
                    raise ValueError(f'Groom must be baked static CURVES/CURVE for fixture: {n}')
                dup=obj.copy(); dup.data=obj.data.copy()
                dup.name='D29 fixture • '+n
                fixture.collection.objects.link(dup);dup.parent=None;dup.matrix_world=o.matrix_world.copy()
                dup.hide_render=False
                clones[role].append((dup,[],[]))
                continue
            mesh=bpy.data.meshes.new_from_object(o,preserve_all_data_layers=True,depsgraph=source_deps)
            dup=bpy.data.objects.new('D29 fixture • '+n,mesh);fixture.collection.objects.link(dup);dup.matrix_world=o.matrix_world.copy()
            original_mats=[slot.material for slot in obj.material_slots]
            indices=[poly.material_index for poly in mesh.polygons]
            if len(original_mats)==0:
                mesh.materials.append(bpy.data.materials.new('D29 unassigned native '+n)); originals=[mesh.materials[0]]
            else:
                originals=original_mats
                if len(mesh.materials)!=len(originals):raise ValueError(f'Material slot count changed on evaluation: {n}')
            clones[role].append((dup, originals, indices))
            if n in selective_clay: clone_active_slots[dup.as_pointer()]=frozenset(selective_clay[n])
    bpy.context.window.scene=fixture
    bpy.context.window.view_layer=fixture.view_layers[0]
    bpy.context.view_layer.update()
    if bpy.context.scene != fixture or bpy.context.evaluated_depsgraph_get().scene != fixture: raise RuntimeError('Inactive fixture scene')
    world=bpy.data.worlds.new('D29 diagnostic world')
    world.use_nodes=True
    bg=world.node_tree.nodes.get('Background')
    bg.inputs['Color'].default_value=(*p['world']['rgb'],1.)
    bg.inputs['Strength'].default_value=p['world']['strength']
    fixture.world=world
    takes=p['takes'] if a.takes is None else [x for x in p['takes'] if x[0] in a.takes]
    lens=bpy.data.cameras.new('D29 ortho fixture'); camera=bpy.data.objects.new('D29 ortho fixture',lens)
    fixture.collection.objects.link(camera); fixture.camera=camera
    lens.type='ORTHO';lens.sensor_fit='HORIZONTAL';lens.clip_start=p['camera']['clip_start'];lens.clip_end=p['camera']['clip_end'];lens.dof.use_dof=p['camera']['dof']
    fixture.render.engine=p['style']['engine'];fixture.cycles.device=p['style']['device'];fixture.cycles.samples=p['style']['samples']
    fixture.cycles.use_denoising=p['style']['denoise']
    fixture.cycles.use_adaptive_sampling=p['style']['adaptive_sampling']
    fixture.cycles.adaptive_threshold=p['style']['adaptive_threshold']
    fixture.cycles.adaptive_min_samples=p['style']['adaptive_min_samples']
    if p['style']['denoise']:
        for prop in ('denoiser','denoising_input_passes','denoising_prefilter','denoising_use_gpu'):
            setattr(fixture.cycles,prop,p['style'][prop])
        if fixture.cycles.denoiser != p['style']['denoiser']:
            raise ValueError('Native CPU denoiser did not set as requested')
    fixture.cycles.seed=p['style']['seed'];fixture.cycles.use_animated_seed=False
    for k,v in p['cycles_bounces'].items():
        setattr(fixture.cycles,k,v)
    renderer=fixture.render
    renderer.resolution_percentage=100;renderer.pixel_aspect_x=1;renderer.pixel_aspect_y=1
    renderer.threads_mode='FIXED';renderer.threads=p['style']['threads'];renderer.film_transparent=False
    renderer.use_compositing=p['style']['compositing'];renderer.use_sequencer=False
    renderer.image_settings.file_format='PNG';renderer.image_settings.color_mode='RGB';renderer.image_settings.color_depth='8'
    fixture.view_settings.view_transform=p['style']['view_transform'];fixture.view_settings.look=p['style']['look']
    fixture.view_settings.gamma=p['style']['gamma'];fixture.view_settings.exposure=p['style']['exposure']
    grouped_clay={k:mk_clay(k,v) for k,v in p['clay'].items()}
    lamps=[]
    for i in range(3):
        data=bpy.data.lights.new(f'D29 lamp {i}','AREA');light=bpy.data.objects.new(data.name,data);fixture.collection.objects.link(light);lamps.append(light)
    for name,preset,lighting,pass_mode in takes:
        opt=p['modes'][preset];az,el=map(math.radians,(opt['az'],opt['el']))
        actual_style={**p['style'],'samples':opt.get('samples',p['style']['samples'])}
        fixture.cycles.samples=actual_style['samples']
        target=Vector([opt['x'],*opt.get("target_yz",p["focal_target_yz"])])
        offset=Vector((math.sin(az)*math.cos(el),-math.cos(az)*math.cos(el), math.sin(el)))
        projection=opt.get('projection',p['camera']['projection'])
        distance=opt.get('distance',p['camera']['distance'])
        lens.type=projection
        lens.sensor_width=opt.get('sensor_mm',36.0)
        lens.shift_x=lens.shift_y=0.0
        if projection=='PERSP':
            lens.lens=opt['lens_mm']
        camera.location=target+offset*distance
        camera.rotation_euler=(-offset).to_track_quat('-Z','Y').to_euler()
        lens.ortho_scale=opt['span'];renderer.resolution_x,renderer.resolution_y=opt['size']
        if 'camera_matrix_world' in opt:
            if projection!='PERSP': raise ValueError('Registered camera requires PERSP')
            camera.matrix_world=Matrix(opt['camera_matrix_world']); w,h=opt['size']; f,cx,cy=opt['intrinsics_px']
            lens.lens=lens.sensor_width*f/w
            lens.shift_x=(w/2-.5-cx)/w; lens.shift_y=(cy-(h/2-.5))/w
            bpy.context.view_layer.update()
            # In pixel-centre convention, principal point and 3D pinhole projection must agree.
            for vtest in [Vector((0.,0.,-.5)),Vector((.025,.001,-.6)),Vector((-.03,.02,-.6))]:
                ndc=world_to_camera_view(fixture,camera,camera.matrix_world@vtest)
                pred=(f*vtest.x/-vtest.z+cx,-f*vtest.y/-vtest.z+cy)
                measured=(ndc.x*w-.5,(1-ndc.y)*h-.5)
                if max(abs(x-y) for x,y in zip(pred,measured))>.005: raise ValueError(f'Projection mismatch: {pred} {measured}')
        for la,(role,location,width,power,height) in zip(lamps,p['lights'][lighting]):
            la.location=location;la.rotation_euler=(Vector(p['light_aim'])-la.location).to_track_quat('-Z','Y').to_euler()
            la.data.shape='DISK' if height is None else 'RECTANGLE'
            la.data.energy=power;la.data.size=width
            if height is not None: la.data.size_y=height
        for role, group in clones.items():
            for o,original_slots,indices in group:
                o.hide_render=role in ('optical','groom') and pass_mode in ('clay','bypass')
                if o.type!='MESH': continue
                for i, orig in enumerate(original_slots):
                    active=clone_active_slots.get(o.as_pointer())
                    o.data.materials[i] = grouped_clay[role] if pass_mode=='clay' and role in grouped_clay and (active is None or i in active) else orig
                for poly,i in zip(o.data.polygons,indices):
                    if poly.material_index!=i:poly.material_index=i
        bpy.context.view_layer.update()
        current=bpy.context.evaluated_depsgraph_get()
        if bpy.context.scene!=fixture or current.scene!=fixture or fixture.camera!=camera: raise RuntimeError('Wrong active fixture or camera')
        actual_camera=camera.evaluated_get(current)
        actual_lamps=[la.evaluated_get(current) for la in lamps]
        def mdelta(a,b):return max(abs(x-y) for aa,bb in zip(a,b) for x,y in zip(aa,bb))
        if mdelta(actual_camera.matrix_world,camera.matrix_world)>1e-5:raise RuntimeError('Camera transform differs in active depsgraph')
        if 'camera_matrix_world' in opt and mdelta(actual_camera.matrix_world,Matrix(opt['camera_matrix_world']))>1e-5:raise RuntimeError('Registered camera matrix differs from frozen')
        for la,expected in zip(actual_lamps,p['lights'][lighting]):
            role,location,width,power,height=expected
            if (la.matrix_world.translation-Vector(location)).length>1e-5:raise RuntimeError('Inactive lamp transform '+role)
            expected_dir=(Vector(p['light_aim'])-Vector(location)).normalized()
            actual_dir=(la.matrix_world.to_quaternion() @ Vector((0.,0.,-1.))).normalized()
            if actual_dir.dot(expected_dir)<.99999:raise RuntimeError('Wrong active lamp aim '+role)
            if abs(la.data.energy-power)>1e-4 or abs(la.data.size-width)>1e-5 or (height is not None and abs(la.data.size_y-height)>1e-5):raise RuntimeError('Wrong active lamp radiance/size '+role)
        frame=dict(camera_mode=preset,lighting_mode=lighting,camera_matrix_world=list(map(list,actual_camera.matrix_world)),
                   camera_settings={**p['camera'],'projection':projection,'distance':distance,'lens_mm':float(lens.lens) if projection=='PERSP' else None,'sensor_width_mm':float(lens.sensor_width)},span=opt['span'] if projection=='ORTHO' else None,width=opt['size'][0],height=opt['size'][1],
                   registered_intrinsics_px=opt.get('intrinsics_px'),lens_shift_xy=[float(lens.shift_x),float(lens.shift_y)],
                   background=p['world'],lighting=[{"matrix":list(map(list,la.matrix_world)),"shape":la.data.shape,"size":la.data.size,"size_y":la.data.size_y if la.data.shape=="RECTANGLE" else None,"power":la.data.energy} for la in actual_lamps],
                   style=actual_style,cycles_bounces=p['cycles_bounces'],material_pass=pass_mode,preset_file_sha256=hashlib.sha256(preset_bytes).hexdigest(),
                   clip_color_output="opaque PNG 8-bit RGB")
        frame['fingerprint_sha256']=hashlib.sha256(compact(frame).encode()).hexdigest()
        for suffix in ('.png','.camera.json'):
            target_path=a.out/(name+suffix)
            if target_path.exists(): raise ValueError(f'Frame exists, use a fresh output directory: {target_path}')
        renderer.filepath=str(a.out/(name+'.png'))
        bpy.ops.render.render(write_still=True,scene=fixture.name)
        (a.out/(name+'.camera.json')).write_text(json.dumps(frame,indent=2))
    if hashlib.sha256(source.read_bytes()).hexdigest()!=digest: raise RuntimeError('Input scene modified on disk')
    (a.out/'render-input.json').write_text(json.dumps({'shape_overrides':overrides,'source_frame':original.frame_current,'source_sha256':digest,'source_blend':bpy.data.filepath,'scene':original.name,'roles':bucket,'source_evaluation':source_context,'fixture_evaluation':'active scene and evaluated camera/lamp transform/energy/size asserted per take','clay_eye_active_slots':selective_clay,'clay_eye_inactive_slots':'retain original materials, not neutralized'},indent=2,ensure_ascii=False))
if __name__=='__main__':main()
