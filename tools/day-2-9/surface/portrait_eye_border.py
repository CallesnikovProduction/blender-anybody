"""Local derivative of frozen Lighting fixture, only fixed render pixel border added. Model-only diagnostic orbit fixture. Blender background 4.3.2. No .blend writes.
Apply explicit object allowlist, render gray and native (no makeup), and export immutable camera/light fingerprints.
"""
import argparse, sys, json, math, hashlib
from pathlib import Path
import bpy
from mathutils import Vector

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
    p.add_argument('--takes',nargs='+',help='specific IDs to run; parameters remain frozen')
    p.add_argument('--groom',nargs='*',default=[],help='exact visible mesh/curve/curves names for dressed native only')
    p.add_argument('--expected-sha',required=True,help='SHA-256 of read-only source blend')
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
    names=[n for ll in bucket.values() for n in ll]
    if len(set(names))!=len(names): raise ValueError('Object roles cannot overlap')
    for role,group in bucket.items():
        for n in group:
            allowed={'MESH','CURVE','CURVES'} if role=='groom' else {'MESH'}
            if n not in original.objects or original.objects[n].type not in allowed:
                raise ValueError(f'Not a supported {role} object in scene {original.name}: {n}')
    bpy.context.window.scene=original
    source_deps=bpy.context.evaluated_depsgraph_get()
    fixture=bpy.data.scenes.new('D29 transient diagnostic')
    fixture.unit_settings.system=original.unit_settings.system
    fixture.unit_settings.scale_length=original.unit_settings.scale_length
    clones={}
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
    bpy.context.window.scene=fixture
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
    fixture.cycles.use_denoising=p['style']['denoise'];fixture.cycles.use_adaptive_sampling=False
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
        if projection=='PERSP':
            lens.lens=opt['lens_mm']
        camera.location=target+offset*distance
        camera.rotation_euler=(-offset).to_track_quat('-Z','Y').to_euler()
        lens.ortho_scale=opt['span'];renderer.resolution_x,renderer.resolution_y=opt['size']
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
                    o.data.materials[i] = grouped_clay[role] if pass_mode=='clay' and role in grouped_clay else orig
                for poly,i in zip(o.data.polygons,indices):
                    if poly.material_index!=i:poly.material_index=i
        bpy.context.view_layer.update()
        frame=dict(camera_mode=preset,lighting_mode=lighting,camera_matrix_world=list(map(list,camera.matrix_world)),
                   camera_settings={**p['camera'],'projection':projection,'distance':distance,'lens_mm':float(lens.lens) if projection=='PERSP' else None,'sensor_width_mm':float(lens.sensor_width)},span=opt['span'] if projection=='ORTHO' else None,width=opt['size'][0],height=opt['size'][1],
                   background=p['world'],lighting=[{"matrix":list(map(list,la.matrix_world)),"shape":la.data.shape,"size":la.data.size,"size_y":la.data.size_y if la.data.shape=="RECTANGLE" else None,"power":la.data.energy} for la in lamps],
                   style=actual_style,cycles_bounces=p['cycles_bounces'],material_pass=pass_mode,preset_file_sha256=hashlib.sha256(preset_bytes).hexdigest(),
                   clip_color_output="opaque PNG 8-bit RGB")
        frame['full_frame_camera_fingerprint_sha256']=hashlib.sha256(compact(frame).encode()).hexdigest()
        boxes={'eye_pos72':(152,114,285,188),'eye_neg63':(148,100,314,186),'eyes_front':(55,137,515,198)}
        if preset not in boxes:raise ValueError('Only agreed eye crops supported')
        x0,y0,x1,y1=boxes[preset]
        ww,hh=renderer.resolution_x,renderer.resolution_y
        renderer.use_border=True
        renderer.use_crop_to_border=False
        renderer.border_min_x=x0/ww;renderer.border_max_x=x1/ww
        renderer.border_min_y=1-y1/hh;renderer.border_max_y=1-y0/hh
        frame['pixel_border_top_left_xyxy']=[x0,y0,x1,y1]
        frame['border_mode']='full native camera raster; uncomputed pixels black outside fixed render rectangle'
        frame['fingerprint_sha256']=hashlib.sha256(compact(frame).encode()).hexdigest()
        for suffix in ('.png','.camera.json'):
            target_path=a.out/(name+suffix)
            if target_path.exists(): raise ValueError(f'Frame exists, use a fresh output directory: {target_path}')
        renderer.filepath=str(a.out/(name+'.png'))
        bpy.ops.render.render(write_still=True,scene=fixture.name)
        (a.out/(name+'.camera.json')).write_text(json.dumps(frame,indent=2))
    (a.out/'render-input.json').write_text(json.dumps({'source_sha256':digest,'source_blend':bpy.data.filepath,'scene':original.name,'roles':bucket},indent=2,ensure_ascii=False))
if __name__=='__main__':main()
