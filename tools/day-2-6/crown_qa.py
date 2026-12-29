"""Read-only model-space cranial guard, for original Scene 11 or new Scene 12.
Run inside Blender: --python crown_qa.py -- OUTPUT.json
Analysis of frozen model files; no media or reference-derived values are used.
"""
import collections,hashlib,json,math,sys
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
O=Path(sys.argv[-1]); details={}
scenes={x.name:bpy.data.scenes[x.name] for x in bpy.data.scenes}
original_prefix='D22 | D22B_IntegratedCervicalSupport'
root=bpy.context.scene

def dg(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def mesh(ob,deps,detail=False):
 oo=ob.evaluated_get(deps); m=oo.to_mesh()
 try:
  m.calc_loop_triangles();P=np.asarray([tuple(oo.matrix_world@v.co) for v in m.vertices],dtype='<f4');T=np.asarray([tuple(t.vertices) for t in m.loop_triangles],dtype='<i4')
  attrs={}
  for n in ('Color','EYE_OPTIC_XZ'):
   a=m.attributes.get(n)
   if a and a.data_type in ('BYTE_COLOR','FLOAT_COLOR','FLOAT2'):
    prop='color' if 'COLOR' in a.data_type else 'vector'; k=4 if prop=='color' else 2
    ab=np.empty(len(a.data)*k,'<f4');a.data.foreach_get(prop,ab);attrs[n]=(a.data_type,a.domain,dg(ab))
  normals=np.asarray([list(k.vector) for k in m.corner_normals],dtype='<f4')
  ks=[]
  if ob.data.shape_keys:
   ks=[(k.name,float(k.value),len(k.data),dg(np.asarray([tuple(v.co) for v in k.data],dtype='<f4'))) for k in ob.data.shape_keys.key_blocks]
  uvs={}
  for u in m.uv_layers:
   a=np.asarray([list(uv.vector) for uv in u.uv],dtype='<f4');uvs[u.name]=dg(a)
  record={'vertices':len(P),'triangles':len(T),'position':dg(P),'triangles_hash':dg(T),'shape_keys':ks,'uv':uvs,'attrs':attrs,'corner_normals':dg(normals),'custom_normals':m.has_custom_normals,'material_slots':[(s.material.name if s.material else None,s.link) for s in ob.material_slots],'face_material_index':dg(np.asarray([s.material_index for s in m.polygons],dtype='<i2'))}
  return (record,P,T) if detail else record
 finally:oo.to_mesh_clear()

def pairs_boundary(P,T):
 e=collections.Counter(tuple(sorted((int(a),int(b)))) for t in T for a,b in zip(t,np.roll(t,-1)))
 return [(a,b) for (a,b),c in e.items() if c==1],sum(c>2 for c in e.values())

def geom(P,T,Pa,Ta):
 Q=P[T]; n=np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]); l=np.linalg.norm(n,axis=1); N=n/np.maximum(l[:,None],1e-12); c=Q.mean(axis=1)
 near=(c[:,2]>.070)&(N[:,2]>.985)
 boundary,bad=pairs_boundary(P,T); old,_=pairs_boundary(Pa,Ta)
 def crop(p,f):return [np.array([p[a],p[b]]) for a,b in f if min(p[a,2],p[b,2])>.055]
 f= crop(P,boundary); e=crop(Pa,old); match=0;distance=[]
 for U in f:
  dz=[min(np.linalg.norm(U-V,axis=1).max(),np.linalg.norm(U-V[::-1],axis=1).max()) for V in e if np.asarray(V).shape==(2,3)];distance.append(None if not dz else float(min(dz)))
  match+=bool(dz and min(dz)<1e-5)
 # Top orthographic picks against actual polygon boundaries, not render normals.
 bv=BVHTree.FromPolygons(P.tolist(),T.tolist(),all_triangles=True); lats={}
 for x in [0,.028,-.028,.051,-.051]:
  Z=[]
  for y in np.arange(-.057,.115,.001):
   v,n,i,t=bv.ray_cast(Vector((x,y,.23)),Vector((0,0,-1)),.20)
   if v is not None:Z.append((float(y),float(v.z)))
  zmax=max([z for y,z in Z],default=0);p=[y for y,z in Z if z>=zmax-.001 and zmax>0]
  lats[str(x)]={'top_mm':round(zmax*1000,3),'span_at_1_mm_from_top_mm':round((max(p)-min(p))*1000,2) if p else None}
 return {'support_max_z_mm':round(float(P[:,2].max())*1000,4),'near_level_geometric_triangles':int(near.sum()),'near_level_geometric_area_mm2':round(float(l[near].sum())*5e5,3),'degenerate_triangles':int((l<1e-11).sum()),'boundary_edges_whole_support':len(boundary),'nonmanifold_edges_whole_support':bad,'protected_cap_rim':{'support_edges_above_55mm':len(f),'face_edges_above_55mm':len(e),'paired_edges_10um_tol':match},'top_probes':lats}

caps={}
for name,sc in scenes.items():
 bpy.context.window.scene=sc;bpy.context.view_layer.update(); deps=bpy.context.evaluated_depsgraph_get()
 data={'render_path':sc.render.filepath,'world':sc.world.name if sc.world else None,'camera':sc.camera.name if sc.camera else None,'objects':{},'view_layers':{v.name:[v.use,sorted(c.name for c in v.layer_collection.children if c.exclude),v.material_override.name if v.material_override else None] for v in sc.view_layers}}
 is_cap=name.startswith(('11 |','12 |')); ms={}
 for ob in sorted(sc.objects,key=lambda o:o.name):
  d={'type':ob.type,'hide_render':ob.hide_render,'hide_viewport':ob.hide_viewport,'transform':[list(v) for v in ob.matrix_world]}
  if ob.type=='MESH':
   if is_cap and (ob.name==original_prefix or ob.name.startswith(('F25 | Face','D26 | Face','D26 | Cranial vault'))):
    m,P,T=mesh(ob,deps,True); ms['face' if 'FaceFit' in ob.name else 'support']=(P,T); d['mesh']=m
   else:d['mesh']=mesh(ob,deps)
  data['objects'][ob.name]=d
 if is_cap:
  caps[name]=geom(*ms['support'],*ms['face']); key=('old' if name.startswith('11 |') else 'new')
  if key=='old':before={k:v[0] for k,v in ms.items()}
  elif set(ms)=={'face','support'}:
   delta={}
   for k,(vo,tr) in ms.items():
    v=before[k]
    if len(vo)>=len(v):
     D=np.linalg.norm(vo[:len(v)]-v,axis=1);p55=v[:,2]<=.055
     delta[k]={'matched_vertex_ids':len(v),'added_tail_vertices':len(vo)-len(v),'changed_vertices':int((D>3e-7).sum()),'changed_z_at_or_below_55mm':int(((D>3e-7)&p55).sum()),'max_delta_mm':round(float(D.max())*1e3,5)}
   caps[name]['delta_by_native_id']=delta
 details[name]=data
resources=dict(images=len(bpy.data.images),texts=len(bpy.data.texts),libraries=len(bpy.data.libraries),paths=list(bpy.utils.blend_paths()),weak=sum(bool(i.library_weak_reference) for i in bpy.data.user_map()))
O.write_text(json.dumps({'active':root.name,'blender':bpy.app.version_string,'resources':resources,'scenes':details,'caps':caps},ensure_ascii=False,indent=2)+'\n')
