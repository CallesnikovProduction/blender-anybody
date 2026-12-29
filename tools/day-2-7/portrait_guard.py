"""Native model-only scene archive, topology, materials, and real iris-bore direction check.
Blender 4.3: blender -b --disable-autoexec FILE.blend --python portrait_guard.py -- OUTPUT.json
Raw detailed witness is not a shareable report; generate aggregate evidence separately.
"""
import bpy,hashlib,json,numpy as np,sys,math
from pathlib import Path
p=Path(sys.argv[-1]); root=bpy.context.scene; scenes={}

def digest_data(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def norm_value(v):
 if v is None or isinstance(v,(str,bool,int,float)):return v
 if isinstance(v,bpy.types.ID):return(v.bl_rna.identifier,v.name)
 try:return [norm_value(z) for z in v]
 except TypeError:return type(v).__name__
def mat(m,seen=()):
 if not m:return None
 tree=m.node_tree
 if not tree:return [m.name,norm_value(m.diffuse_color)]
 def node_data(t):
  if t.name in seen: return ['Recursive',t.name]
  nodes={}
  for n in sorted(t.nodes,key=lambda q:q.name):
   data={'kind':n.bl_idname,'inputs':[[s.identifier,norm_value(getattr(s,'default_value',None))] for s in n.inputs]}
   for k in ('data_type','operation','distribution','interpolation','noise_dimensions','noise_type','voronoi_dimensions','feature','distance','blend_type','attribute_name','uv_map','layer_name','space','target','is_active_output','subsurface_method'):
    if hasattr(n,k):data[k]=norm_value(getattr(n,k))
   if hasattr(n,'color_ramp'):data['ramp']=[[r.position,list(r.color)] for r in n.color_ramp.elements]
   if n.type=='GROUP' and n.node_tree:data['group']=node_data(n.node_tree)
   nodes[n.name]=data
  return [nodes,sorted((l.from_node.name,l.from_socket.identifier,l.to_node.name,l.to_socket.identifier) for l in t.links)]
 return [m.name,norm_value(m.diffuse_color),node_data(tree)]
material={m.name:digest_data(np.frombuffer(json.dumps(mat(m),sort_keys=True).encode(),dtype='u1')) for m in bpy.data.materials}

def point(source,key,num,typ):
 if source is None or not len(source):return None
 x=np.empty(len(source)*num,dtype=typ);source.foreach_get(key,x);return x.reshape(-1,num)
def mesh(obj,deps):
 ev=obj.evaluated_get(deps);m=ev.to_mesh()
 try:
  local=point(m.vertices,'co',3,'<f4');k=np.asarray([list(x) for x in ev.matrix_world],dtype='<f8'); world=np.asarray(local@k[:3,:3].T+k[:3,3],dtype='<f4')
  m.calc_loop_triangles();poly=point(m.loop_triangles,'vertices',3,'<i4');norm=point(m.corner_normals,'vector',3,'<f4')
  c=m.color_attributes.get('Color');attrs={'Color':digest_data(point(c.data,'color',4,'<f4'))} if c else {}
  uv={q.name:digest_data(point(q.uv,'vector',2,'<f4')) for q in m.uv_layers}
  ks={q.name:[q.value,digest_data(point(q.data,'co',3,'<f4'))] for q in obj.data.shape_keys.key_blocks} if obj.data.shape_keys else {}
  return {'vertices':len(local),'triangle_count':len(poly),'local':digest_data(local),'world':digest_data(world),'geometry':digest_data(poly),'normals':digest_data(norm),'attributes':attrs,'uv':uv,'shape_keys':ks,'material_indices':digest_data(point(m.polygons,'material_index',1,'<i4'))},world
 finally:ev.to_mesh_clear()

def bore(w):
 if len(w)!=4096:return None
 f=np.mean(w[:128].astype('float64'),axis=0);b=np.mean(w[-128:].astype('float64'),axis=0)
 n=f-b; xy=math.degrees(math.atan2(n[0],-n[1])); elev=math.degrees(math.atan2(n[2],math.hypot(n[0],n[1])))
 return f,n/np.linalg.norm(n),xy,elev

def convergent(eyes):
 if len(eyes)!=2:return {}
 a,da,ya,ea=eyes['R'];b,db,yb,eb=eyes['L'];D=np.stack([da,-db],axis=1);z=np.linalg.lstsq(D,b-a,rcond=None)[0];u=a+z[0]*da;v=b+z[1]*db
 # A bound to discriminate genuinely finite common target from two parallel float-noise axes.
 converges=min(z)>0 and max(z)<5 and np.linalg.norm(u-v)<.004
 return {'r_yaw_deg':round(ya,4),'l_yaw_deg':round(yb,4),'r_up_deg':round(ea,4),'l_up_deg':round(eb,4),'has_forward_common_target':bool(converges),
   'closest_axis_separation_mm':round(float(np.linalg.norm(u-v))*1000,4) if converges else None,
   'mean_target_distance_m':round(float(np.mean(z)),4) if converges else None}
for sc in bpy.data.scenes:
 bpy.context.window.scene=sc;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();eyes={};os={}
 for o in sorted(sc.objects,key=lambda x:x.name):
  m=[(q.material.name,material[q.material.name],q.link) if q.material else (None,None,q.link) for q in o.material_slots]
  o0={'type':o.type,'hide_render':o.hide_render,'hide_viewport':o.hide_viewport,'matrix':[list(v) for v in o.matrix_world],'materials':m}
  if o.type=='MESH':
   detail,w=mesh(o,deps);o0['mesh']=detail
   if 'Iris diaphragm ' in o.name and sc.name.startswith(('12 |','13 |')):eyes[o.name[-1]]=bore(w)
  if o.type=='CAMERA':o0['optics']=[o.data.type,o.data.lens,o.data.ortho_scale,o.data.clip_start,o.data.clip_end,o.data.sensor_width]
  if o.type=='LIGHT':o0['light']=[o.data.type,o.data.energy,list(o.data.color),getattr(o.data,'size',None)]
  os[o.name]=o0
 scenes[sc.name]={'view_layers':{v.name:[v.use,bool(v.material_override),sorted((l.name,l.exclude) for l in v.layer_collection.children)] for v in sc.view_layers},
  'objects':os,'eye_direction':convergent(eyes),'camera':sc.camera.name if sc.camera else None,'render_path':sc.render.filepath}
resources={'images':len(bpy.data.images),'libraries':len(bpy.data.libraries),'texts':len(bpy.data.texts),'paths':list(bpy.utils.blend_paths()),'weak_links':sum(bool(k.library_weak_reference) for k in bpy.data.user_map())}
p.write_text(json.dumps({'version':bpy.app.version_string,'active':root.name,'scenes':scenes,'resources':resources},indent=2,ensure_ascii=False)+'\n')
