"""Model-only, SHA-pinned D26 crown and seam diagnostic; does not save/load new meshes.
Run from Blender: blender -b --disable-autoexec -t 3 INPUT.blend --python-exit-code 1 --python crown_probe.py -- RECIPE.json OUTPUT
"""
from array import array
from collections import Counter,defaultdict
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

BASE_SKIN='Skin • procedural reflected-color prior'
MODES=('stock','clay','paint-only','smooth-normal','true-normal')
def digest(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def fingerprint(ob):
    h=hashlib.sha256(); m=ob.data
    h.update(array('d',[x for r in ob.matrix_world for x in r]).tobytes())
    for v in m.vertices: h.update(array('f',v.co).tobytes())
    for f in m.polygons: h.update(array('i',[len(f.vertices),f.material_index,int(f.use_smooth),*f.vertices]).tobytes())
    for uv in m.uv_layers:
        h.update(uv.name.encode()); a=array('f',[0])*(2*len(uv.data));uv.data.foreach_get('uv',a);h.update(a.tobytes())
    for color in m.color_attributes:
        h.update(color.name.encode());a=array('f',[0])*(4*len(color.data));color.data.foreach_get('color',a);h.update(a.tobytes())
    a=array('f',[0])*(3*len(m.corner_normals));m.corner_normals.foreach_get('vector',a);h.update(a.tobytes())
    for slot in ob.material_slots:
        h.update((slot.link+' ' + slot.name).encode())
        material=slot.material
        if not (material and material.use_nodes and material.node_tree):continue
        for n in material.node_tree.nodes:
            h.update((n.bl_idname+ ' '+n.name +' '+str(getattr(n,'distribution',''))).encode())
            for inp in n.inputs:
                if hasattr(inp,'default_value'):
                    val=inp.default_value
                    h.update((inp.identifier+str(tuple(val) if hasattr(val,'__len__') and not isinstance(val,str) else val)).encode())
        for l in material.node_tree.links:
            h.update((l.from_node.name+l.from_socket.identifier+'->'+l.to_node.name+l.to_socket.identifier).encode())
    return h.hexdigest()
def boundaries(mesh):
    edge_faces=defaultdict(list)
    for face in mesh.polygons:
        for e in face.edge_keys: edge_faces[tuple(sorted(e))].append(face.index)
    return {e:fs[0] for e,fs in edge_faces.items() if len(fs)==1},edge_faces
def evaluated(obj,dg):
    eo=obj.evaluated_get(dg);mesh=eo.to_mesh()
    matrix=eo.matrix_world.copy()
    normals=matrix.to_3x3().inverted_safe().transposed()
    verts=[matrix@v.co for v in mesh.vertices]
    faces=[tuple(f.vertices) for f in mesh.polygons]
    tree=BVHTree.FromPolygons(verts,faces,all_triangles=all(len(f)==3 for f in faces))
    rim,_=boundaries(mesh)
    rim_faces={e:(normals@mesh.polygons[f].normal).normalized() for e,f in rim.items()}
    corner=defaultdict(list)
    for x,n in zip(mesh.loops,mesh.corner_normals,strict=True): corner[x.vertex_index].append(normals@n.vector)
    vertex_norm={i:sum(l,Vector()).normalized() for i,l in corner.items()}
    field=mesh.color_attributes.get('Color')
    colors={i:tuple(d.color[:3]) for i,d in enumerate(field.data)} if field and field.domain=='POINT' else None
    own=dict(vertices=len(verts),polys=len(faces),world_z_mm=[1000*min(v.z for v in verts),1000*max(v.z for v in verts)],
        raw_has_custom_normals=obj.data.has_custom_normals,evaluated_has_custom_normals=mesh.has_custom_normals,normal_domain=mesh.normals_domain,
        smooth_face_count=sum(p.use_smooth for p in mesh.polygons),modifiers=[[m.name,m.type,m.show_render] for m in obj.modifiers],
        color_attributes=[[a.name,a.domain,a.data_type] for a in mesh.color_attributes],uv_names=[u.name for u in mesh.uv_layers],
        boundary_edges=len(rim),slot_histogram=dict(Counter(p.material_index for p in mesh.polygons)),crown_slots=dict(Counter(p.material_index for p in mesh.polygons if (matrix@p.center).z>.076)),
        slots=[slot.name for slot in obj.material_slots])
    eo.to_mesh_clear()
    return {'object':obj.name,'vertices':verts,'tree':tree,'rim_faces':rim_faces,'vnorm':vertex_norm,'colors':colors,'inventory':own}
def q95(values):
    val=np.asarray(values,dtype=float)
    return {k:round(float(q),6) for k,q in zip(('min','p50','p95','max'),np.percentile(val,[0,50,95,100]))} if len(val) else {}
def compare_rim(a,b):
    ids=set(v for e in b['rim_faces'] for v in e)
    if not ids: return {'error':'support has no evaluated boundary; use local profiles'}
    kd=KDTree(len(ids))
    for j in ids:kd.insert(b['vertices'][j],j)
    kd.balance()
    pairs=[];wsp=[]
    for e,fn in a['rim_faces'].items():
        v0,v1=(a['vertices'][i] for i in e)
        pos=(v0+v1)/2
        if pos.z<-.018: continue
        _,j0,d0=kd.find(v0);_,j1,d1=kd.find(v1)
        n=b['rim_faces'].get(tuple(sorted((j0,j1))))
        if n is None or max(d0,d1)>.0005:continue
        magnitudes=[a['vnorm'][i].angle(b['vnorm'][j],0) for i,j in zip(e,(j0,j1))]
        delta=[]
        if a['colors'] is not None and b['colors'] is not None:
            delta=[float(np.linalg.norm(np.array(a['colors'][i])-np.array(b['colors'][j]))) for i,j in zip(e,(j0,j1))]
        region='crown/forehead' if pos.z>.065 else 'temple/side'
        pairs.append(dict(zone=region,face_edge=e,support_edge=[j0,j1],midpoint_world_mm=[1000*x for x in pos],
                          coordinate_gap_mm=1000*max(d0,d1),true_normal_jump_deg=math.degrees(fn.angle(n,0)),
                          smooth_corner_averaged_normal_jump_deg=[math.degrees(u) for u in magnitudes],
                          linear_rgb_distance=delta))
    for zone in ('crown/forehead','temple/side'):
        p=[x for x in pairs if x['zone']==zone]
        wsp.append(dict(zone=zone,n=len(p),coordinate_gap_mm=q95([x['coordinate_gap_mm'] for x in p]),
                        true_normal_jump_deg=q95([x['true_normal_jump_deg'] for x in p]),
                        smooth_corner_averaged_normal_jump_deg=q95([v for x in p for v in x['smooth_corner_averaged_normal_jump_deg']]),
                        linear_rgb_distance=q95([v for x in p for v in x['linear_rgb_distance']])))
    return {'pairs':pairs,'summary':wsp}
def trace(entries):
    sec={}
    for x in (-30,.2,30):
        row=[]
        for y in range(-55,120):
            o=Vector((x/1000,y/1000,.185)); ray=Vector((0,0,-1))
            candidates=[(entry,entry['tree'].ray_cast(o,ray,.30)) for entry in entries]
            hits=[t for t in candidates if t[1][0] is not None]
            if not hits:continue
            entry,r=min(hits,key=lambda t:t[1][3])
            row.append(dict(y_mm=y,z_mm=round(r[0].z*1000,5),owner=entry['object'],true_nz=round(r[1].z,6)))
        focus=[a for a in row if -20<=a['y_mm']<=10]
        sec[str(x)]={'profile':row,'section_y_neg20_pos10_mm':{'z_mm':q95([p['z_mm'] for p in focus]),'true_normal_z':q95([p['true_nz'] for p in focus])}}
    return sec
def ray_silhouette(entries,camera,target,width):
    """Camera-frontal orthographic upper silhouette from horizontal first-hit rays."""
    right=camera.matrix_world.to_quaternion()@Vector((1,0,0))
    up=camera.matrix_world.to_quaternion()@Vector((0,1,0))
    look=up.cross(right)
    mid=camera.matrix_world.translation
    data=[]
    for x_mm in range(-100,101,2):
        hit=None
        for y_mm in range(110,-41,-1):
            o=mid+right*(x_mm/1000)+up*(y_mm/1000)
            for e in entries:
                if e['tree'].ray_cast(o,look,1.3)[0] is not None:hit=y_mm;break
            if hit is not None:break
        if hit is not None: data.append([x_mm,hit])
    return data
def make_probe(mode):
    material=bpy.data.materials.new('D26 diagnostic | '+mode);material.use_nodes=True
    nd=material.node_tree.nodes;lk=material.node_tree.links;nd.clear()
    out=nd.new('ShaderNodeOutputMaterial')
    if mode=='clay':
        bs=nd.new('ShaderNodeBsdfDiffuse')
        bs.inputs['Color'].default_value=(.42,.42,.42,1)
        bs.inputs['Roughness'].default_value=.22
        sh=bs.outputs[0]
    else:
        n=nd.new('ShaderNodeEmission')
        n.inputs['Strength'].default_value=1
        if mode=='paint-only':
            color=nd.new('ShaderNodeVertexColor');color.layer_name='Color'
            lk.new(color.outputs['Color'],n.inputs['Color'])
        else:
            geo=nd.new('ShaderNodeNewGeometry')
            vec='True Normal' if mode=='true-normal' else 'Normal'
            half=nd.new('ShaderNodeVectorMath');half.operation='MULTIPLY_ADD'
            half.inputs[1].default_value=(.5,.5,.5);half.inputs[2].default_value=(.5,.5,.5)
            lk.new(geo.outputs[vec],half.inputs[0]);lk.new(half.outputs['Vector'],n.inputs['Color'])
        sh=n.outputs[0]
    lk.new(sh,out.inputs['Surface'])
    return material
def apply_probe(objects,material):
    prior=[]
    for o in objects:
        for i,slot in enumerate(o.material_slots):
            prior.append((o,i,slot.link,slot.material))
            slot.link='OBJECT';slot.material=material
    return prior
def restore(prior):
    for o,i,link,m in reversed(prior):
        slot=o.material_slots[i]
        if link=='DATA':
            slot.material=None;slot.link='DATA'
            assert slot.material==m
        else:slot.material=m
def area(scene,name,size,power,pos,target):
    da=bpy.data.lights.new(name,'AREA');da.size=size;da.energy=power
    o=bpy.data.objects.new(name,da);scene.collection.objects.link(o)
    o.location=pos;o.rotation_euler=(target-o.location).to_track_quat('-Z','Y').to_euler()
    return o
def rig(scene, case, camera, target):
    ay,pi=map(math.radians,(case['yaw'],case['pitch']))
    camera.location=target+Vector((math.sin(ay)*math.cos(pi),-math.cos(ay)*math.cos(pi),math.sin(pi)))*.57
    camera.rotation_euler=(target-camera.location).to_track_quat('-Z','Y').to_euler()
    bpy.context.view_layer.update()
def metrics(scene,cfg,objs):
    dg=bpy.context.evaluated_depsgraph_get()
    en=[evaluated(o,dg) for o in objs]
    dependency=[]
    for o in objs:
      for slot in o.material_slots:
        m=slot.material
        if not (m and m.name.startswith(BASE_SKIN) and m.use_nodes):continue
        if any(x['name']==m.name for x in dependency):continue
        t=m.node_tree; nl=[(n.bl_idname,getattr(n,'layer_name',None),getattr(n,'image',None) is not None) for n in t.nodes]
        dependency.append({'name':m.name,'node_types':[list(v) for v in nl],
            'links':[[l.from_node.name,l.from_socket.name,l.to_node.name,l.to_socket.name] for l in t.links]})
    return en,{'inventory':{e['object']:e['inventory'] for e in en},'seam':compare_rim(*en[:2]) if len(en)>=2 else {'error':'single shell'},'upper_sections':trace(en),'skin_dependency':dependency}
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recipe',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--metrics-only', action='store_true')
    a=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    out=a.output.resolve();out.mkdir(exist_ok=True,parents=True)
    cfg=json.loads(a.recipe.read_text()); sha=digest(bpy.data.filepath)
    if sha!=cfg['sha256']:raise ValueError(f'wrong input SHA: {sha}')
    scene=bpy.data.scenes[cfg['scene']];bpy.context.window.scene=scene
    objs=[scene.objects[name] for name in cfg['faces']]
    if any(o.name.startswith('Head F25') for o in objs):raise ValueError('Optics in control target list')
    eyes={o.name:o for o in scene.objects if o.type=='MESH' and o.name.startswith('Head F25 |')}
    if len(eyes)!=8 and cfg.get('eye_count',8):raise ValueError(f'Expected eight immutable Head F25 mesh objects, saw {len(eyes)}')
    before={n:fingerprint(o) for n,o in eyes.items()}
    en,diag=metrics(scene,cfg,objs)
    diag.update(recipe=cfg,input_sha=sha,blender=bpy.app.version_string,protected_eye_fingerprints=before,render_outputs=[],view_info={})
    if not a.metrics_only:
        for layer in scene.view_layers:
            layer.use=layer==bpy.context.view_layer
            layer.material_override=None
        for o in scene.objects:
            if o.type=='LIGHT':o.hide_render=True
        target=Vector(cfg.get('aim',[.0002,.021,-.014]))
        data=bpy.data.cameras.new('D26 diagnostic camera');camera=bpy.data.objects.new(data.name,data)
        scene.collection.objects.link(camera);scene.camera=camera
        data.type='ORTHO';data.ortho_scale=cfg.get('width_m',.247);data.clip_start=.001;data.clip_end=8
        w=bpy.data.worlds.new('D26 diagnostic world');w.use_nodes=True
        w.node_tree.nodes['Background'].inputs['Color'].default_value=(.18,.19,.20,1)
        w.node_tree.nodes['Background'].inputs['Strength'].default_value=.44
        scene.world=w
        fill=area(scene,'D26 fill',.31,8.0,Vector((.12,-.23,-.063)),target)
        key=area(scene,'D26 elevated sweep key',.18,19.5,Vector((-.20,-.26,.37)),target)
        r=scene.render;r.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.use_denoising=False;scene.cycles.seed=19
        r.resolution_x,r.resolution_y=cfg.get('resolution',[700,700]);r.resolution_percentage=100
        r.image_settings.file_format='PNG';r.image_settings.color_mode='RGB'
        r.use_border=False;r.film_transparent=False;scene.use_nodes=False;r.use_sequencer=False
        scene.view_settings.view_transform='AgX';scene.view_settings.look='None';scene.view_settings.gamma=1;scene.view_settings.exposure=-.25
        for case in cfg['cases']:
            rig(scene,case,camera,target)
            name=case['label']
            diag['view_info'][name]=dict(camera_matrix=[list(row) for row in camera.matrix_world],
                key_world=list(key.location),fill_world=list(fill.location),width_m=data.ortho_scale,
                upper_render_independent_silhouette=ray_silhouette(en,camera,target,data.ortho_scale))
            for mode in case['modes']:
                prior=[] if mode=='stock' else apply_probe(objs,make_probe(mode))
                scene.cycles.samples=cfg.get('samples',20) if mode in ('stock','clay') else 8
                n=f"{cfg['phase']}-{name}-{mode}.png"
                r.filepath=str(out/n)
                try:bpy.ops.render.render(scene=scene.name,write_still=True)
                finally:restore(prior)
                diag['render_outputs'].append(n)
    assert before=={n:fingerprint(o) for n,o in eyes.items()},'Eye fingerprint changed!'
    assert sha==digest(bpy.data.filepath),'Source file was modified'
    (out/(cfg['phase']+'-diagnostics.json')).write_text(json.dumps(diag,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
