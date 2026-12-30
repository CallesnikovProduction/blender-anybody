"""Cold read only: compare model role geometry/UV/shape and native attribute/slot contract."""
import argparse,sys,bpy,hashlib,json,numpy as np
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--sha',required=True);p.add_argument('--out',type=Path,required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath);assert hashlib.sha256(src.read_bytes()).hexdigest()==a.sha
s=next(s for s in bpy.data.scenes if s.name.startswith('19 |'));bpy.context.window.scene=s;bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
from mathutils.kdtree import KDTree
def h(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()
def vertices(m):return h(np.array([v.co[:] for v in m.vertices],dtype=np.float32))
def norms(m):return h(np.array([n.vector[:] for n in m.corner_normals],dtype=np.float32))
rows={}
for o in sorted(s.objects,key=lambda o:o.name):
 if not o.name.startswith('D33 |') or o.type!='MESH':continue
 m=o.data;ev=o.evaluated_get(dg);E=ev.to_mesh()
 try:
  r=dict(mesh=m.name,vertices=len(m.vertices),polys=len(m.polygons),links=[k.link for k in o.material_slots], material_slots=[k.material.name if k.material else None for k in o.material_slots],
       coords=vertices(m),eval_coords=vertices(E),normals=norms(m),eval_normals=norms(E),polys_sha=hashlib.sha256(json.dumps([list(p.vertices) for p in m.polygons]).encode()).hexdigest(),
       indices=h(np.array([p.material_index for p in m.polygons],dtype=np.int32)),
       transform=[list(x) for x in o.matrix_world],UV={q.name:h(np.array([k.uv[:] for k in q.data],dtype=np.float32)) for q in m.uv_layers},
       color={q.name:h(np.array([k.color[:] for k in q.data],dtype=np.float32)) for q in m.color_attributes},
       keys={q.name: {'coords':h(np.array([v.co[:] for v in q.data],dtype=np.float32)),'value':q.value,'relative':q.relative_key.name} for q in m.shape_keys.key_blocks} if m.shape_keys else {},
       attrs={q.name:{'type':q.data_type,'domain':q.domain,'size':len(q.data)} for q in m.attributes if not q.name.startswith('D33_')},
       evaluated_surface_fields={q.name:len(q.data) for q in E.attributes if q.name.startswith('D33_')})
  fields={}
  for n in [q.name for q in m.attributes if q.name.startswith('D33_')]:
   f=m.attributes[n];data=np.array([v.vector[:] if f.data_type=='FLOAT_VECTOR' else v.value for v in f.data],dtype=np.float32)
   fields[n]={'sha':h(data),'count':len(data),'min':float(data.min()),'max':float(data.max()),'finite':bool(np.isfinite(data).all())}
  r['surface_fields']=fields;rows[o.name]=r
 finally:ev.to_mesh_clear()
# Match real coincident seam and assert attached rest positions and cosmetic fields
f=s.objects['D33 | FaceFit and folded lid margins'];v=s.objects['D33 | Cranial vault and cervical support'];kd=KDTree(len(v.data.vertices))
for q in v.data.vertices:kd.insert(q.co,q.index)
kd.balance();pairs=[]
for i in f.data.vertices:
 _,j,dist=kd.find(i.co)
 if dist<=1.e-6:pairs.append((i.index,int(j)))
guard={'coincident_face_support_vertices':len(pairs)}
if f.data.attributes.get('D33_SkinRest'):
 field=lambda o,n,i: o.data.attributes['D33_'+n].data[i]
 guard.update(rest_equal_max=max((field(f,'SkinRest',i).vector-field(v,'SkinRest',j).vector).length for i,j in pairs),
              min_face_seam_upper_m=min(field(f,'UpperD',i).value for i,j in pairs),
              min_face_seam_lower_m=min(field(f,'LowerD',i).value for i,j in pairs),
              min_face_seam_liner_m=min(field(f,'LinerD',i).value for i,j in pairs),
              max_face_seam_lip_m=max(field(f,'LipD',i).value for i,j in pairs))
 inside={q.index for q in f.vertex_groups if q.name.endswith(('rim','ring1','ring2','canthi')) and q.name.startswith('E24')}
 held=[x.index for x in f.data.vertices if any(g.group in inside and g.weight>.1 for g in x.groups)]
 guard['eye_contact_vertices']=len(held)
 guard['min_eye_contact_liner_m']=min(field(f,'LinerD',i).value for i in held)
 t=bpy.data.node_groups['D33 | Makeup and tissue controls'];guard['native_controls']={n.name:n.outputs[0].default_value for n in t.nodes if n.type=='VALUE'}
a.out.write_text(json.dumps({'source_sha':a.sha,'rows':rows,'seam_and_lid_guard':guard},indent=2)+'\n');assert hashlib.sha256(src.read_bytes()).hexdigest()==a.sha
