"""Model-only structural inventory of accepted S16. No reference geometry."""
import bpy,numpy as np,json,collections
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
p=Path(__file__).parent
s=next(x for x in bpy.data.scenes if x.name.startswith('16 |'));bpy.context.window.scene=s;bpy.context.view_layer.update()
dg=bpy.context.evaluated_depsgraph_get();pref='D210'
def mesh(o):
 q=o.evaluated_get(dg);m=q.to_mesh();m.calc_loop_triangles()
 v=np.array([q.matrix_world@x.co for x in m.vertices],float);f=np.array([tuple(t.vertices) for t in m.loop_triangles]);q.to_mesh_clear();return v,f
def bv(v,f):return BVHTree.FromPolygons(v,f,all_triangles=True)
def sect(v,f,axis,z):
 T=v[f];d=T[:,:,axis]-z;out=[]
 for i in np.flatnonzero((d.min(1)<=0)&(d.max(1)>=0)):
  for a,b in ((0,1),(1,2),(2,0)):
   x,y=d[i,a],d[i,b]
   if abs(x)<1e-9:out.append(T[i,a])
   elif x*y<0:out.append(T[i,a]+x/(x-y)*(T[i,b]-T[i,a]))
 return np.array(out).reshape(-1,3)
names=('FaceFit and folded lid margins','Cranial vault and cervical support')
os=[s.objects[pref+' | '+n] for n in names];M=[mesh(o) for o in os];F,T=M[0];S,U=M[1]
P=np.vstack((F,S));Q=np.vstack((T,U+len(F)));K=bv(P,Q)
meta={'scene':s.name,'file':bpy.data.filepath,'model_only':True,'parts':{},'sections':{},'groups':{},'contacts':{},'crown':{}}
data={'face':F,'face_tri':T,'support':S,'support_tri':U}
for n,o,(v,f) in zip(names,os,M):
 e=collections.Counter(tuple(sorted((int(t[i]),int(t[(i+1)%3])))) for t in f for i in range(3));b=[x for k,z in e.items() if z==1 for x in k]
 meta['parts'][n]={'v':len(v),'faces':len(f),'bounds_model_mm':np.array([v.min(0),v.max(0)]).tolist(),'boundary_vertices':len(set(b)),'shape_keys':[(k.name,k.value) for k in o.data.shape_keys.key_blocks] if o.data.shape_keys else [],'custom_normals':o.data.has_custom_normals}
 for g in o.vertex_groups:
  ids=[x.index for x in o.data.vertices if any(j.group==g.index and j.weight>0 for j in x.groups)]
  meta['groups'][n+' | '+g.name]={'count':len(ids),'ids':ids,'bbox_mm':(np.array([v[ids].min(0),v[ids].max(0)])*1e3).tolist() if ids else None}
 for ob in s.objects:
  if ob.type!='MESH' or ob in os:continue
  j,k=mesh(ob);data[ob.name.split(' | ',1)[1].replace(' ','_')+'_v']=j
  hits=bv(v,f).overlap(bv(j,k))
  if hits:
   ids=np.unique(f[[a for a,b in hits]].ravel())
   meta['contacts'][n+'→'+ob.name]={'pairs':len(hits),'vertices':ids.tolist(),'bbox_mm':(np.array([v[ids].min(0),v[ids].max(0)])*1e3).tolist()}
for z in [97,95,90,85,80,75,70,65,55,50,40,26,8,-18,-34,-48,-62,-78,-90,-100]:
 ss=[sect(v,f,2,z/1000) for v,f in M];q=np.concatenate(ss,0)
 meta['sections'][str(z)]={n:{'bounds_mm':(np.array([v.min(0),v.max(0)])*1e3).tolist(),'width_mm':float(np.ptp(v[:,0])*1e3),'depth_mm':float(np.ptp(v[:,1])*1e3)} for n,v in zip(('face','support','whole'),(*ss,q)) if len(v)}
# Top height map in fixed model XY. Distinguish low upper head from a horizontal plateau.
xs=np.arange(-65,66,5);ys=np.arange(-40,111,5);Z=np.full((len(ys),len(xs)),np.nan)
for iy,y in enumerate(ys):
 for ix,x in enumerate(xs):
  q,n,i,d=K.ray_cast(Vector((x/1000,y/1000,.2)),Vector((0,0,-1)),.16)
  if q is not None:Z[iy,ix]=q.z*1e3
meta['crown']['height_grid_mm']=np.where(np.isnan(Z),-999,Z).tolist();meta['crown']['X_mm']=xs.tolist();meta['crown']['Y_mm']=ys.tolist()
tri=P[Q];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);a=np.linalg.norm(n,axis=1);nz=n[:,2]/np.maximum(a,1e-20);cent=tri.mean(1)
for z in [65,70,75,80,85,90]:
 mask=cent[:,2]>z/1000;flat=mask&(nz>.96)
 meta['crown'][str(z)]={'area_mm2':float(a[mask].sum()*.5e6),'near_horizontal_area_mm2':float(a[flat].sum()*.5e6),'triangle_count':int(mask.sum())}
peak=float(P[:,2].max()*1e3);meta['crown']['peak_mm']=peak;meta['crown']['top_grid_points_within_2_mm']=int(np.sum(Z>=peak-2))
meta['crown']['top_grid_points_within_5_mm']=int(np.sum(Z>=peak-5))
meta['crown']['peak_world_mm']=(P[np.argmax(P[:,2])]*1e3).tolist()
# Roots of native fibers (for dependency planning only).
for o in s.objects:
 if o.type=='CURVES':
  roots=np.array([o.matrix_world@o.data.points[c.first_point_index].position for c in o.data.curves],float);data[o.name.split(' | ',1)[1].replace(' ','_')+'_roots']=roots
  meta['parts'][o.name]={'roots':len(roots),'bounds_mm':(np.array([roots.min(0),roots.max(0)])*1e3).tolist()}
data.update(top_x=xs,top_y=ys,top_z=Z)
(p/'native-structure.json').write_text(json.dumps(meta,indent=2));np.savez_compressed(p/'native-structure.npz',**data)
print('meta',json.dumps({k:v for k,v in meta.items() if k not in ('groups','contacts','crown')},indent=1),flush=True)
print('crown', {k:v for k,v in meta['crown'].items() if k not in ('height_grid_mm','X_mm','Y_mm')},flush=True)
print('groups',[(k,v['count'],v['bbox_mm']) for k,v in meta['groups'].items()],flush=True)
print('contacts',[(k,v['pairs'],v['bbox_mm']) for k,v in meta['contacts'].items()],flush=True)
