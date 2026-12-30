"""Exact native surface linkage / boundary / bore / UV fingerprint. Read-only.
Semantic material fingerprints intentionally ignore material datablock/instance names
but include shader node names, settings, inputs, ramps, and graph connections.
"""
import argparse,bpy,json,numpy as np,hashlib,sys
from collections import Counter
from pathlib import Path
def sha(a):return hashlib.sha256(a).hexdigest()
def file_sha(f):return sha(Path(f).read_bytes())
def H(a):return sha(json.dumps(a,sort_keys=True,separators=(',',':')).encode())
def val(v):
    if v is None or isinstance(v,(str,int,float,bool)):return v
    if isinstance(v,bpy.types.ID):return {'type':v.bl_rna.identifier,'name':v.name}
    try:return list(v)
    except TypeError:return type(v).__name__
def node_snapshot(n):
    settings={}
    for k in ('operation','distribution','subsurface_method','blend_type','voronoi_dimensions','distance','feature','noise_dimensions','noise_type','normalize','interpolation_type','data_type','clamp','clamp_factor','clamp_result','use_clamp','space','vector_type','gradient_type','uv_map','attribute_name','attribute_type','invert','is_active_output','target'):
        if hasattr(n,k):settings[k]=val(getattr(n,k))
    if hasattr(n,'color_ramp'):
        cr=n.color_ramp;settings['color_ramp']={'mode':cr.color_mode,'hue_interp':cr.hue_interpolation,'interp':cr.interpolation,'elements':[(v.position,list(v.color)) for v in cr.elements]}
    node=dict(name=n.name,type=n.bl_idname,settings=settings,inputs=[])
    for i,x in enumerate(n.inputs):
        if hasattr(x,'default_value'):node['inputs'].append((i,x.identifier,val(x.default_value),bool(x.is_linked)))
    if getattr(n,'node_tree',None) and n.type=='GROUP':node['group']=tree_snapshot(n.node_tree)
    if n.type=='TEX_IMAGE' and n.image:node['image']={'name':n.image.name,'source':n.image.source,'packed':bool(n.image.packed_file)}
    return node
def tree_snapshot(t):
    links=[(l.from_node.name,l.from_socket.identifier,l.to_node.name,l.to_socket.identifier,l.is_valid,l.is_muted) for l in t.links]
    return {'nodes':[node_snapshot(n) for n in sorted(t.nodes,key=lambda n:n.name)],'links':sorted(links)}
def material(m):
    if not m:return None
    state={'use_nodes':m.use_nodes,'diffuse_color':list(m.diffuse_color),'blend':getattr(m,'surface_render_method',None),'use_transparency_overlap':getattr(m,'use_transparency_overlap',None),'metallic':m.metallic,'roughness':m.roughness,'graph':tree_snapshot(m.node_tree) if m.use_nodes and m.node_tree else None}
    return {'name':m.name,'semantic_sha':H(state),'state':state}
def mesh(obj):
    m=obj.data;P=[tuple(v.vertices) for v in m.polygons]
    V=np.empty(len(m.vertices)*3,dtype=np.float32);m.vertices.foreach_get('co',V);V=V.reshape((-1,3))
    I=np.empty(len(m.polygons),dtype=np.int32);m.polygons.foreach_get('material_index',I)
    UV={}
    for q in m.uv_layers:
        arr=np.empty(len(q.data)*2,dtype=np.float32);q.data.foreach_get('uv',arr);UV[q.name]={'length':len(q.data),'sha':sha(arr.tobytes()),'active_render':q.active_render}
    labels={}
    for q in m.attributes:
        if q.domain=='FACE' and q.data_type=='INT' and ('Boundary' in q.name or 'Region' in q.name or 'Interface' in q.name):
            arr=np.empty(len(q.data),dtype=np.int32);q.data.foreach_get('value',arr)
            labels[q.name]={'domain':q.domain,'type':q.data_type,'counts':Counter(map(int,arr)),'sha':sha(arr.tobytes()),'same_as_material_index':bool(np.array_equal(arr,I))}
    state={'name':obj.name,'matrix':[[float(x) for x in a] for a in obj.matrix_world], 'shape_vertex_sha':sha(V.tobytes()),'topology_sha':H(P),'vertex_count':len(V),'face_count':len(P),'slot_counts':Counter(map(int,I)),'slot_index_sha':sha(I.tobytes()),'slots':[{'link':slot.link,'material':material(slot.material)} for slot in obj.material_slots],'uv':UV,'tags':labels}
    if 'Iris diaphragm' in obj.name:
        assert len(V)==4096
        w=np.array(obj.matrix_world,float);world=V@w[:3,:3].T+w[:3,3]
        front=world[:128].mean(axis=0);rear=world[-128:].mean(axis=0);axis=(front-rear)/np.linalg.norm(front-rear)
        state['bore']={'front_centroid_xyz':front.tolist(),'rear_centroid_xyz':rear.tolist(),'axis':axis.tolist(),'bore_front_sha':sha(V[:128].tobytes()),'bore_rear_sha':sha(V[-128:].tobytes())}
    return state
P=argparse.ArgumentParser();P.add_argument('--sha',required=True);P.add_argument('--scene',type=int,required=True);P.add_argument('--prefix',required=True);P.add_argument('--out',type=Path,required=True)
a=P.parse_args(sys.argv[sys.argv.index('--')+1:]);assert file_sha(bpy.data.filepath)==a.sha
s=next(s for s in bpy.data.scenes if s.name.startswith(f'{a.scene:02} |'));bpy.context.window.scene=s;bpy.context.view_layer.update();result={}
for name in ('FaceFit and folded lid margins','Cranial vault and cervical support','Corneal shell R','Corneal shell L','Scleral volume R','Scleral volume L','Iris diaphragm R','Iris diaphragm L','Pupil baffle R','Pupil baffle L'):
    result[name]=mesh(s.objects[f'{a.prefix} | {name}'])
for side in ('R','L'):
    tag=result[f'Corneal shell {side}']['tags']['D28_OpticalBoundary']
    assert tag['same_as_material_index'] and set(tag['counts'])=={0,1,2}
a.out.write_text(json.dumps({'source_sha':a.sha,'scene':s.name,'roles':result},indent=2)+'\n');assert file_sha(bpy.data.filepath)==a.sha
