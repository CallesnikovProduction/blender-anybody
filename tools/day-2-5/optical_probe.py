"""D25 optics-only local Cycles probe. No source .blend saves.
Toy: blender -b --factory-startup --disable-autoexec -t 2 --python-exit-code 1 --python optical_probe.py -- toy recipe.json /path/out
B/E/F: blender -b --disable-autoexec -t 2 input.blend --python-exit-code 1 --python optical_probe.py -- model recipe.json /path/out
"""
import argparse
from array import array
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

import bpy
import bmesh
from mathutils import Vector

MATERIALS = {
    'sclera': (.52,.40,1.39),
    'iris': (.145,.54,1.39),
    'pupil': (.019,.58,1.39),
    'colored_insert':(.40,.46,1.50),
    'projected_insert':(.52,.42,1.38)
}
DEFAULTS={'ior':1.376,'cornea_roughness':.045,'shadow_ray_pass':True,'sclera_gray':.52}
CASES=(
    dict(label='front-keyL',yaw=0,pitch=2,key=-1),
    dict(label='yaw18-keyL',yaw=18,pitch=2,key=-1),
    dict(label='front-keyR',yaw=0,pitch=2,key=1),
)
def hash_file(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def topology(obj):
    m=obj.data
    edge_counts=Counter()
    edge_directions=Counter()
    for poly in m.polygons:
        row=tuple(poly.vertices)
        for a,b in zip(row,row[1:]+row[:1]):
            e=tuple(sorted((a,b)))
            edge_counts[e]+=1
            edge_directions[e]+=1 if a<b else -1
    bm=bmesh.new()
    try:
        bm.from_mesh(m)
        vol=bm.calc_volume(signed=True)*obj.matrix_world.to_3x3().determinant()
    finally: bm.free()
    return dict(v=len(m.vertices),f=len(m.polygons),open=sum(v==1 for v in edge_counts.values()),
        nonmanifold=sum(v>2 for v in edge_counts.values()),
        mismatched_winding=sum(edge_directions[e]!=0 for e,v in edge_counts.items() if v==2),
        world_signed_volume_m3=vol)
def stamp(obj):
    h=hashlib.sha256()
    m=obj.data
    h.update(array('d',[x for r in obj.matrix_world for x in r]).tobytes())
    for v in m.vertices: h.update(array('f',v.co).tobytes())
    for p in m.polygons:
        h.update(array('i',[len(p.vertices),p.material_index,int(p.use_smooth),*p.vertices]).tobytes())
    for uv in m.uv_layers:
        a=array('f',[0])*(2*len(uv.data)); uv.data.foreach_get('uv',a)
        h.update(uv.name.encode()); h.update(a.tobytes())
    for c in m.color_attributes:
        a=array('f',[0])*(4*len(c.data)); c.data.foreach_get('color',a)
        h.update(c.name.encode()); h.update(a.tobytes())
    return h.hexdigest()
def resolve_targets(scene, rows):
    out=[]
    seen=set()
    for row in rows:
        role=row['role']
        ob=scene.objects[row['object']]
        i=row['slot']
        if (role not in set(MATERIALS)|{'cornea'} or ob.type!='MESH' or ob.hide_render or i<0
                or i>=len(ob.material_slots) or not any(p.material_index==i for p in ob.data.polygons)):
            raise ValueError(f'Invalid target: {row}')
        if (ob.name,i) in seen: raise ValueError(f'Duplicate target {row}')
        seen.add((ob.name,i))
        if row.get('expected_material') is not None:
            current=ob.material_slots[i].material
            if current is None or current.name!=row['expected_material']:
                raise ValueError(f'Frozen material slot mismatch: {row}')
        if role=='cornea':
            t=topology(ob)
            if (not row.get('anatomy_certified_thickness_and_nesting') or len(ob.modifiers)
                or t['open'] or t['nonmanifold'] or t['mismatched_winding'] or t['world_signed_volume_m3']<=0):
                raise ValueError(f'No refraction on an unqualified shell: {row} ({t})')
        if role=='colored_insert' and ob.data.color_attributes.get(row.get('attribute','Color')) is None:
            raise ValueError(f'Missing color mapping {row}')
        if role in {'projected_insert','iris'} and 'optic_uv' in row:
            if not ob.data.uv_layers.get(row['optic_uv']): raise ValueError(f'Missing optic UV {row}')
            if not (0 < row['metres_per_full_uv'] and all(0<u<1 for u in row['center_uv'])):
                raise ValueError(f'Invalid optic UV contact {row}')
        out.append((ob,i,row))
    return out
def bw_rgba(v): return (v,v,v,1)
def mix_color(nodes,links,factor,left,right):
    n=nodes.new('ShaderNodeMixRGB')
    links.new(factor,n.inputs[0])
    for src,inp in ((left,n.inputs[1]),(right,n.inputs[2])):
        if isinstance(src,tuple): inp.default_value=src
        else: links.new(src,inp)
    return n.outputs['Color']
def radial_colors(nodes,links,row):
    uv=nodes.new('ShaderNodeUVMap'); uv.uv_map=row['optic_uv']
    length=nodes.new('ShaderNodeVectorMath'); length.operation='DISTANCE'
    length.inputs[1].default_value=(*row['center_uv'],0)
    links.new(uv.outputs['UV'],length.inputs[0])
    def mask(mm,width):
        radius=mm/(1000*row['metres_per_full_uv'])
        w=width/(1000*row['metres_per_full_uv'])
        n=nodes.new('ShaderNodeMapRange'); n.interpolation_type='SMOOTHSTEP'; n.clamp=True
        for k,v in (('From Min',radius-w/2),('From Max',radius+w/2),('To Min',1),('To Max',0)):
            n.inputs[k].default_value=v
        links.new(length.outputs['Value'],n.inputs['Value'])
        return n.outputs['Result']
    iris=mix_color(nodes,links,mask(row.get('iris_radius_mm',6.25),.50),bw_rgba(.52),bw_rgba(.145))
    return mix_color(nodes,links,mask(row.get('pupil_radius_mm',2.58),.35),iris,bw_rgba(.019))
def build_material(row, mode='optical', settings=None):
    """Object-slot compatible native material; not a geometry authoring function."""
    opts=dict(DEFAULTS,**(settings or {}))
    if mode not in {'optical','clay','no-cornea','raw-glass'}: raise ValueError(mode)
    role=row['role']
    material=bpy.data.materials.new(f'D25 | {mode} | {role}')
    material.use_nodes=True
    nd=material.node_tree.nodes; lk=material.node_tree.links; nd.clear()
    out=nd.new('ShaderNodeOutputMaterial')
    if role=='cornea':
        if mode in {'clay','no-cornea'}:
            surface=nd.new('ShaderNodeBsdfTransparent').outputs[0]
        else:
            glass=nd.new('ShaderNodeBsdfGlass')
            glass.distribution='BECKMANN'
            glass.inputs['Color'].default_value=(1,1,1,1)
            glass.inputs['IOR'].default_value=opts['ior']
            glass.inputs['Roughness'].default_value=opts['cornea_roughness']
            surface=glass.outputs[0]
            if mode!='raw-glass' and opts['shadow_ray_pass']:
                # Only stochastic shadow rays bypass the thin lens: eye glints/refraction
                # remain actual camera-path Fresnel; no claim of complete eye caustics.
                path=nd.new('ShaderNodeLightPath')
                bypass=nd.new('ShaderNodeBsdfTransparent')
                mix=nd.new('ShaderNodeMixShader')
                lk.new(path.outputs['Is Shadow Ray'],mix.inputs[0])
                lk.new(surface,mix.inputs[1]); lk.new(bypass.outputs[0],mix.inputs[2])
                surface=mix.outputs[0]
    elif mode=='clay':
        d=nd.new('ShaderNodeBsdfDiffuse')
        d.inputs['Color'].default_value=bw_rgba(.39)
        d.inputs['Roughness'].default_value=.10
        surface=d.outputs[0]
    else:
        color,rough,ior=MATERIALS[role]
        if role=='sclera':
            color=float(opts['sclera_gray'])
            if not .25 <= color <= .65: raise ValueError('Neutral diagnostic sclera outside admissible range')
        bs=nd.new('ShaderNodeBsdfPrincipled')
        bs.inputs['Base Color'].default_value=bw_rgba(color)
        bs.inputs['Roughness'].default_value=rough
        bs.inputs['IOR'].default_value=ior
        if role=='sclera':
            bs.inputs['Subsurface Weight'].default_value=.035
            bs.inputs['Subsurface Scale'].default_value=.001
        if role=='colored_insert':
            vc=nd.new('ShaderNodeVertexColor'); vc.layer_name=row.get('attribute','Color')
            gray=nd.new('ShaderNodeRGBToBW')
            lk.new(vc.outputs['Color'],gray.inputs['Color'])
            lk.new(gray.outputs['Val'],bs.inputs['Base Color'])
        if role in {'projected_insert','iris'} and 'optic_uv' in row:
            lk.new(radial_colors(nd,lk,row),bs.inputs['Base Color'])
        surface=bs.outputs[0]
    lk.new(surface,out.inputs['Surface'])
    # Readable graph left-to-right even when imported in the shader editor.
    depths={}
    def walk(node,depth):
        if depths.get(node,-1)>=depth:return
        depths[node]=depth
        for inp in node.inputs:
            for link in inp.links: walk(link.from_node,depth+1)
    walk(out,0)
    slots=Counter()
    for node in nd:
        col=depths.get(node,0)
        node.location=(-210*col,-240*slots[col]); slots[col]+=1
    return material
def apply_materials(targets, mode, settings):
    if mode=='original': return []
    prior=[]
    try:
        for obj,i,row in targets:
            slot=obj.material_slots[i]
            prior.append((obj,i,slot.link,slot.material))
            slot.link='OBJECT'
            slot.material=build_material(row,mode,settings)
    except Exception:
        restore_materials(prior)
        raise
    return prior
def restore_materials(prior):
    for ob,i,link,original in reversed(prior):
        slot=ob.material_slots[i]
        if link=='DATA':
            slot.material=None; slot.link='DATA'
            if slot.material!=original: raise RuntimeError(f'Original DATA slot changed: {ob.name}:{i}')
        else: slot.material=original

def apply_f_materials(scene, *, prefix="", settings=None, certified_shells=False, mode="optical"):
    """Set only the eight explicit F slots, including "Head " prefixed copies.
    Pass certified_shells=True only after checking closed lens and nesting on the input.
    Returns the same rollback records accepted by restore_materials(). No IO or rig edits.
    """
    contract={"sclera":("Scleral volume","Sclera"),"cornea":("Corneal shell","Cornea"),
              "iris":("Iris diaphragm","Iris"),"pupil":("Pupil baffle","Pupil baffle")}
    rows=[]
    for role,(name,material) in contract.items():
        for side in ("R","L"):
            rows.append(dict(object=f"{prefix}F25 | {name} {side}", slot=0,role=role,
                expected_material=f"F25 | {material}",anatomy_certified_thickness_and_nesting=certified_shells))
    return apply_materials(resolve_targets(scene,rows),mode,settings)

def lathe(scene,name,profile,n=96):
    """Cyclic azimuth layers of an ordered radial section, in m, forward -Y."""
    verts=[]; rings=[]; faces=[]
    for r,y in profile:
        if r==0:
            rings.append([len(verts)]); verts.append((0,y,0)); continue
        rings.append(list(range(len(verts),len(verts)+n)))
        for j in range(n):
            angle=2*math.pi*j/n
            verts.append((r*math.cos(angle),y,r*math.sin(angle)))
    for a,b in zip(rings,rings[1:]):
        if len(a)==1: faces.extend((a[0],b[(j+1)%n],b[j]) for j in range(n))
        elif len(b)==1: faces.extend((a[j],a[(j+1)%n],b[0]) for j in range(n))
        else: faces.extend((a[j],a[(j+1)%n],b[(j+1)%n],b[j]) for j in range(n))
    m=bpy.data.meshes.new(name)
    m.from_pydata(verts,[],faces); m.update()
    bm=bmesh.new()
    bm.from_mesh(m); bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
    bm.to_mesh(m);bm.free()
    o=bpy.data.objects.new(name,m);scene.collection.objects.link(o)
    for p in m.polygons:p.use_smooth=True
    return o
def synthetic_scene():
    s=bpy.data.scenes.new('D25 | Synthetic separate optics')
    bpy.context.window.scene=s
    # Model-independent coordinates: corneal air shell with 0.50 mm thickness,
    # iris 3.40 mm behind apex; outer cap radius 6.8 mm.
    step=[i*.0068/36 for i in range(37)]
    cap=lambda r: -.0158 + .00825-math.sqrt(.00825**2-r*r)
    cornea=[(r,cap(r)) for r in step]+[(r,cap(r)+.00050) for r in reversed(step)]
    profiles={
        'cornea':cornea,
        'iris':[(.00255,-.0121),(.0027,-.01225),(.0032,-.0124),(.0050,-.01255),(.0061,-.01218),(.00647,-.01181),(.00655,-.01172)],
        'pupil':[(0,-.0119),(.00245,-.0119),(.0027,-.0121)],
        'sclera':[(.00645,-.01282),(.00694,-.01247),(.008,-.0116),(.0095,-.0092),(.0115,-.0060),(.0123,-.001),
                  (.0123,.002),(.0116,.0062),(.0093,.0105),(.0055,.0136),(0,.0145)]
    }
    rows=[]
    for role,profile in profiles.items():
        o=lathe(s,'Toy '+role,profile)
        o.data.materials.append(bpy.data.materials.new('Toy input '+role))
        rows.append(dict(object=o.name,slot=0,role=role,anatomy_certified_thickness_and_nesting=(role=='cornea')))
    return s,rows
def area(scene,name,size,power):
    data=bpy.data.lights.new(name,'AREA');data.size=size;data.energy=power
    o=bpy.data.objects.new(name,data);scene.collection.objects.link(o)
    return o
def aim(obj,location,target):
    obj.location=location
    obj.rotation_euler=(target-obj.location).to_track_quat('-Z','Y').to_euler()
def by_mode(args,cfg,s,rows):
    target=Vector(cfg['target'])
    scale=cfg['light_scale']
    width=cfg['width_m']
    camdat=bpy.data.cameras.new('D25 diagnostic camera')
    cam=bpy.data.objects.new(camdat.name,camdat); s.collection.objects.link(cam);s.camera=cam
    camdat.type='ORTHO';camdat.ortho_scale=width
    camdat.clip_start=.0008;camdat.clip_end=8
    for o in s.objects:
        if o.type=='LIGHT':o.hide_render=True
    for l in s.view_layers:
        l.material_override=None
    world=bpy.data.worlds.new('D25 controlled gray environment')
    world.use_nodes=True
    bg=world.node_tree.nodes['Background']
    bg.inputs['Color'].default_value=(.24,.24,.24,1)
    bg.inputs['Strength'].default_value=.45
    s.world=world
    key=area(s,'D25 directional key',.018*scale,.52*scale**2)
    fill=area(s,'D25 fixed soft fill',.10*scale,.26*scale**2)
    aim(fill,target+Vector((-.006,-.079,-.008))*scale,target)
    s.render.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=cfg['samples']
    s.cycles.seed=20;s.cycles.use_denoising=False
    s.cycles.max_bounces=12;s.cycles.transmission_bounces=8;s.cycles.glossy_bounces=6;s.cycles.transparent_max_bounces=12
    s.render.resolution_x,s.render.resolution_y=cfg['resolution'];s.render.resolution_percentage=100
    s.render.pixel_aspect_x=s.render.pixel_aspect_y=1;s.render.use_border=False
    s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB'
    s.render.film_transparent=False;s.use_nodes=False;s.render.use_sequencer=False
    s.view_settings.view_transform='AgX';s.view_settings.look='None';s.view_settings.exposure=-.25;s.view_settings.gamma=1
    bpy.context.view_layer.update()
    targets=resolve_targets(s,rows)
    eyes={o.name:o for o,i,r in targets}
    original={n:stamp(o) for n,o in eyes.items()}
    manifest=dict(blender=bpy.app.version_string,config=cfg,outputs=[],conditions={},geometry_hashes=original,
                  topology={n:topology(o) for n,o in eyes.items()})
    for case in cfg.get('cases',CASES):
        label=case['label']
        theta=math.radians(case['yaw']);pitch=math.radians(case['pitch'])
        aim(cam,target+Vector((math.sin(theta)*math.cos(pitch),-math.cos(theta)*math.cos(pitch),math.sin(pitch)))*.21*scale,target)
        if case['key']==-1: offset=(-.048,-.068,.032)
        elif case['key']==1: offset=(.048,-.068,.019)
        else: raise ValueError(case)
        key.data.size = float(case.get('key_base_size_m', .018))*scale
        key.data.energy = float(case.get('key_base_watts', .52))*scale**2
        aim(key,target+Vector(offset)*scale,target)
        bpy.context.view_layer.update()
        p=list(cam.matrix_world.translation);r=list(cam.matrix_world.to_quaternion()@Vector((1,0,0)));u=list(cam.matrix_world.to_quaternion()@Vector((0,1,0)))
        manifest['conditions'][label]=dict(camera_world=p,camera_right_world=r,camera_up_world=u,key_world=list(key.location),
                                          fill_world=list(fill.location),key_size_m=key.data.size,key_watts=key.data.energy,fill_watts=fill.data.energy)
        for mode in case.get('modes',cfg['modes']):
            prior=apply_materials(targets,mode,cfg.get('shader'))
            try:
                assert original=={n:stamp(o) for n,o in eyes.items()}, 'Optics probe edited geometry (abort)'
                name=f"{cfg['phase']}-{label}-{mode}.png"
                s.render.filepath=str(args.output/name)
                bpy.ops.render.render(scene=s.name,write_still=True)
                manifest['outputs'].append(name)
            finally:restore_materials(prior)
    (args.output/f"{cfg['phase']}-manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind',choices=['toy','model'])
    parser.add_argument('recipe',type=Path)
    parser.add_argument('output',type=Path)
    a=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    a.output=a.output.resolve();a.output.mkdir(exist_ok=True,parents=True)
    cfg=json.loads(a.recipe.read_text())
    if a.kind=='toy': s,rows=synthetic_scene()
    else:
        sha=hash_file(bpy.data.filepath)
        if sha!=cfg['sha256']: raise ValueError(f'Wrong input SHA: {sha}')
        s=bpy.data.scenes[cfg['scene']]
        bpy.context.window.scene=s
        rows=cfg['targets']
    by_mode(a,cfg,s,rows)
    if a.kind=='model' and hash_file(bpy.data.filepath)!=cfg['sha256']:
        raise RuntimeError('Source file changed on disk.')

if __name__=='__main__':main()
