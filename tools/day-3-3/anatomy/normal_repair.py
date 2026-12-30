"""Preserve original true mesh and restore custom seam-normal continuity after B.
Only selected S19 support fans within a bounded geodesic neighborhood of changed
seam vertices are corrected. No normals baked from photographs or shading masks."""
import bpy,numpy as np,heapq
from mathutils import Vector
from cranial_mass import native,smooth

def repair_lower_support_normals(scene,plan,config):
 face,support=plan['objects'];fi,si=plan['seam'];M=plan['native']
 bpy.context.view_layer.update();A=[native(o) for o in (face,support)]
 def angle(a,b):return np.degrees(np.arccos(np.clip(np.sum(a*b,axis=1),-1,1)))
 old=angle(M[0][2][fi],M[1][2][si]);bad=angle(A[0][2][fi],A[1][2][si])
 # Only genuinely moved lower seam pairs. Corrections=shortest rotations from
 # evaluated inherited custom fan to matching actual face fan.
 active=np.linalg.norm(plan['field'][1],axis=1)>1e-10
 ids=[k for k,j in enumerate(si) if active[j] and bad[k]-old[k]>.2]
 if not ids:return {'affected_seam_vertices':0,'max_growth_before':float(max(bad-old))}
 e=support.evaluated_get(bpy.context.evaluated_depsgraph_get());m=e.to_mesh()
 try:
  coords=np.array([v.co[:] for v in m.vertices],dtype=np.float32)
  L=np.array([l.vertex_index for l in m.loops],int)
  normals=np.array([n.vector[:] for n in m.corner_normals],float)
 finally:e.to_mesh_clear()
 worldN=support.matrix_world.to_3x3().inverted_safe().transposed();localN=worldN.inverted_safe()
 Q=A[1][0];edges=[set() for _ in Q]
 for x in support.data.edges:
  i,j=x.vertices;edges[i].add(j);edges[j].add(i)
 geom=active.copy()
 for i in np.flatnonzero(active):
  for j in edges[i]:geom[j]=True
 # The edit is in the actual affected lower support fan, not an arbitrary normal wash.
 # Smooth weighting of geodesic rotations towards unmodified adjacent region.
 rad=config.get('normal_fan_radius_m',.022)
 rot={};dist={}
 for k in ids:
  j=int(si[k]);R=Vector(A[1][2][j]).rotation_difference(Vector(A[0][2][fi[k]]));axis=np.array(R.axis,float);rot[j]=axis*R.angle
  d=np.full(len(Q),np.inf);d[j]=0.;heap=[(0.,j)]
  while heap:
   h,u=heapq.heappop(heap)
   if h>d[u]+1e-12 or h>=rad:continue
   for v in edges[u]:
    g=h+float(np.linalg.norm(Q[u]-Q[v]))
    if g<d[v] and g<rad:d[v]=g;heapq.heappush(heap,(g,v))
  dist[j]=d
 from mathutils import Quaternion
 target=normals.copy();modified=set();seam_map={int(si[k]):int(fi[k]) for k in ids}
 for i,vi in enumerate(L):
  v=int(vi)
  if v in seam_map:
   target[i]=np.array((localN@Vector(A[0][2][seam_map[v]])).normalized());modified.add(v);continue
  if not geom[v]:continue
  weights=np.array([float(1-smooth(dist[j][v]/rad)) if np.isfinite(dist[j][v]) else 0. for j in rot])
  if not np.any(weights):continue
  # Sum of smooth rotations, bounded by their convex combination and strongest taper.
  rv=(np.array(list(rot.values()))*weights[:,None]).sum(0)/weights.sum()*weights.max()
  t=float(np.linalg.norm(rv))
  if t<1e-8:continue
  u=Quaternion(Vector(rv/t),t)@(worldN@Vector(normals[i])).normalized()
  target[i]=np.array((localN@u).normalized());modified.add(v)
 # Encode the target native custom normals in the selected *evaluated* fan
 # geometry. Raw Basis (and all existing shape-key coordinates) are restored
 # byte-exact. Custom normal storage encodes local fan angles, not world vectors.
 raw=np.array([v.co[:] for v in support.data.vertices],dtype=np.float32)
 keys={k.name:np.array([v.co[:] for v in k.data],dtype=np.float32) for k in support.data.shape_keys.key_blocks}
 original_sharp=np.array([e.use_edge_sharp for e in support.data.edges],bool)
 support.data.vertices.foreach_set('co',coords.ravel());support.data.update()
 support.data.normals_split_custom_set([tuple(x) for x in target])
 support.data.vertices.foreach_set('co',raw.ravel());support.data.update()
 bpy.context.view_layer.update()
 assert np.array_equal(raw,np.array([v.co[:] for v in support.data.vertices],dtype=np.float32))
 assert all(np.array_equal(v,np.array([x.co[:] for x in support.data.shape_keys.key_blocks[k].data],dtype=np.float32)) for k,v in keys.items())
 assert np.array_equal(original_sharp,np.array([e.use_edge_sharp for e in support.data.edges],bool))
 final=[native(o) for o in (face,support)]
 assert all(np.array_equal(a[0],b[0]) for a,b in zip(A,final))
 n=angle(final[0][2][fi],final[1][2][si])
 e=support.evaluated_get(bpy.context.evaluated_depsgraph_get());m=e.to_mesh()
 try:actual=np.array([q.vector[:] for q in m.corner_normals],float)
 finally:e.to_mesh_clear()
 untouched=~np.isin(L,list(modified));ang=angle(normals,actual)
 target_ang=angle(target,actual)
 return {'affected_seam_vertices':len(ids),'corrected_support_fan_vertices':len(modified),'max_growth_before_deg':float(max(bad-old)),'max_growth_after_deg':float(max(n-old)),'max_seam_angle_after_deg':float(n.max()),'target_loop_error_deg':float(target_ang.max()),'untouched_loop_normal_change_deg':float(ang[untouched].max()),'untouched_loop_p99_deg':float(np.percentile(ang[untouched],99)),'geometry_and_key_coordinates_exact':True}
