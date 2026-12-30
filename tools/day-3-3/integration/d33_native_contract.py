"""Cold native payload witness for selected scenes; no source media or camera marks.
Complements portrait_guard.py with every actual vertex/UV/region/calibration
attribute, including custom Surface and Groom control attributes. Local output
only. Blender 4.3.x.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import bpy,numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--expected-sha',required=True);p.add_argument('--out',required=True,type=Path);p.add_argument('--scenes',nargs='+',type=int,default=[16,19]);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath);digest=lambda x:hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
assert hashlib.sha256(src.read_bytes()).hexdigest()==a.expected_sha
assert not a.out.exists()

def attr_signature(attr):
    n=len(attr.data); common=[attr.domain,attr.data_type,n]
    if n==0:return common+['empty']
    # Inspect the real RNA field/type; fail closed if unsupported instead of
    # substituting its nominal name for attribute bytes.
    candidates={'FLOAT':('value','<f4',1), 'INT':('value','<i4',1),'INT8':('value','<i4',1),
      'BOOLEAN':('value','?',1),'FLOAT_VECTOR':('vector','<f4',3),'FLOAT2':('vector','<f4',2),
      'FLOAT_COLOR':('color','<f4',4),'BYTE_COLOR':('color','<f4',4),
      'INT32_2D':('value','<i4',2),'QUATERNION':('value','<f4',4),'FLOAT4X4':('value','<f4',16)}
    if attr.data_type=='STRING':
        data=json.dumps([getattr(x,'value') for x in attr.data],sort_keys=True,ensure_ascii=False).encode();return common+[hashlib.sha256(data).hexdigest()]
    assert attr.data_type in candidates,(attr.name,attr.data_type)
    prop,dt,width=candidates[attr.data_type]
    assert hasattr(attr.data[0],prop),(attr.name,attr.data_type,prop,[p.identifier for p in attr.data[0].bl_rna.properties])
    x=np.empty(n*width,dtype=dt)
    # foreach_get is faster and preserves the exact stored precision, including
    # 500k curve controls. Int8 values read into i32 for portable equality.
    try:attr.data.foreach_get(prop,x)
    except (TypeError,RuntimeError,ValueError):
        seq=[getattr(k,prop) for k in attr.data];x=np.asarray(seq,dtype=dt).reshape(-1);assert len(x)==n*width
    return common+[digest(x)]

def attrs(data):return {q.name:attr_signature(q) for q in sorted(data.attributes,key=lambda q:q.name)}
def coord(collection,prop,dtype,width):
    ar=np.empty(len(collection)*width,dtype=dtype)
    if len(collection):collection.foreach_get(prop,ar)
    return digest(ar)
def witness(scene):
    bpy.context.window.scene=scene;bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();out={}
    for o in sorted(scene.objects,key=lambda x:x.name):
      q={'type':o.type,'matrix_world':digest(np.asarray(o.matrix_world,dtype='<f8')),'materials':[(m.link,m.material.name if m.material else None) for m in o.material_slots]}
      if o.type=='MESH':
        dat=o.data;ev=o.evaluated_get(dg);mesh=ev.to_mesh();mesh.calc_loop_triangles()
        try:
          q['original_mesh']={'vertices':len(dat.vertices),'edges':len(dat.edges),'polygons':len(dat.polygons),'attrs':attrs(dat),'coords':coord(dat.vertices,'co','<f4',3)}
          q['evaluated_mesh']={'vertices':len(mesh.vertices),'triangles':len(mesh.loop_triangles),'attrs':attrs(mesh),'coords':coord(mesh.vertices,'co','<f4',3),'triangles_sha':coord(mesh.loop_triangles,'vertices','<i4',3)}
          if dat.shape_keys:q['keys']={k.name:[k.value,coord(k.data,'co','<f4',3)] for k in dat.shape_keys.key_blocks}
        finally:ev.to_mesh_clear()
      elif o.type=='CURVES':
        dat=o.data;q['curves']={'n':len(dat.curves),'points':len(dat.points),'attrs':attrs(dat)}
      out[o.name]=q
    return {'objects':out,'layers':sorted(v.name for v in scene.view_layers)}
ss={int(s.name[:2]):s for s in bpy.data.scenes}
report={'source_sha':a.expected_sha,'version':bpy.app.version_string,'scenes':{str(k):witness(ss[k]) for k in a.scenes}}
a.out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
