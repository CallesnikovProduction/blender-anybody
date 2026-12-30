"""Cold actual candidate comparison to historical I in the same Blender file."""
import bpy,sys,json,numpy as np,collections,hashlib
from pathlib import Path
from mathutils import Vector
p=Path(__file__).parent;sys.path.insert(0,str(p))
from anterior_eye import *
c=json.loads((p/'pilot-config.json').read_text())
s0=next(s for s in bpy.data.scenes if s.name.startswith('16 |'));s1=next(s for s in bpy.data.scenes if s.name.startswith('18 |'))
def mesh_state(s,prefix):
 bpy.context.window.scene=s;bpy.context.view_layer.update()
 return {o.name.split(' | ',1)[1]:(world(o),tris(o),[(m.link,m.material.name if m.material else None) for m in o.material_slots],tuple(p.material_index for p in o.data.polygons),tuple((a.name,a.domain,a.data_type) for a in o.data.attributes),{a.name:np.array([tuple(x.uv) for x in a.data],dtype=np.float32) for a in o.data.uv_layers},np.array(o.matrix_world)) for o in s.objects if o.type=='MESH' and o.name.startswith(prefix+' | ')}
A=mesh_state(s0,'D210');B=mesh_state(s1,'D32')
report={'native_sha':hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest(),'scene':s1.name,'unchanged':{},'side':{}}
for n in A.keys()&B.keys():
 a,b=A[n],B[n]
 report['unchanged'][n]={'same_world':bool(np.array_equal(a[0],b[0])),'same_triangles':bool(np.array_equal(a[1],b[1])),'slots_poly_attributes':a[2:5]==b[2:5],'same_transform':bool(np.array_equal(a[6],b[6])),'uv_exact':a[5].keys()==b[5].keys() and all(np.array_equal(a[5][k],b[5][k]) for k in a[5])}
bpy.context.window.scene=s1;bpy.context.view_layer.update();F,Ff=face_state(s1,'D32');Ft=tree(F,Ff)
for side in 'RL':
 a={n:A[n+' '+side][:2] for n in ROLES};b={n:B[n+' '+side][0] for n in ROLES}
 q=validate(a,b,Ft,c)
 S,Sf=a['Scleral volume'];Sn=b['Scleral volume'];C,Cf=a['Corneal shell'];Cn=b['Corneal shell'];I,If=a['Iris diaphragm'];In=b['Iris diaphragm']
 # Exact outer meridian locus, sampled exterior facets, not just vertices.
 ring=(np.median(Sf,axis=1).astype(int)-1)//128;idx=np.flatnonzero(ring>=30);Ft0=tree(S,Sf[idx]);Ft1=tree(Sn,Sf[idx])
 def sample_distance(v,f,T):
  pts=v[f];q=np.concatenate((pts.reshape(-1,3),pts.mean(1),(pts[:,0]+pts[:,1])*.5,(pts[:,1]+pts[:,2])*.5,(pts[:,2]+pts[:,0])*.5))
  # Exclude the intentional new transparent window migration strip from comparison: physical boundary length changes.
  ds=np.array([T.find_nearest(Vector(x))[3] for x in q])*1e3
  return np.percentile(ds,[0,50,90,99,100]).tolist()
 q['outer_locus_old_to_new_mm']=sample_distance(S,Sf[idx],Ft1)
 q['outer_locus_new_to_old_mm']=sample_distance(Sn,Sf[idx],Ft0)
 # On the unified outer *physical* window/opaque surface, compare tessellated
 # surface samples both ways; unlike sclera-only distance this does not conflate
 # migrating the material boundary with changing the external eye shape.
 cf=Cf[np.max(Cf,axis=1)<=3456];g=np.vstack((Sf[idx],cf+len(S)))
 old_out=np.vstack((S,C));new_out=np.vstack((Sn,Cn))
 q['combined_outer_old_to_new_mm']=sample_distance(old_out,g,tree(new_out,g))
 q['combined_outer_new_to_old_mm']=sample_distance(new_out,g,tree(old_out,g))
 # Signed clearance at actual iris-front vertices and edge/centroid samples to corneal closed solid.
 tc=tree(Cn,Cf);f=If[np.max(If,axis=1)<16*128];P=In[f];samples=np.concatenate((In[:16*128],P.mean(1),(P[:,0]+P[:,1])*.5,(P[:,1]+P[:,2])*.5,(P[:,2]+P[:,0])*.5))
 def nearest_signed(x):
  y,n,j,d=tc.find_nearest(Vector(x));return float((Vector(x)-y).dot(n))*1e3
 signed=np.array([nearest_signed(x) for x in samples]);q['iris_front_signed_clearance_mm']=np.percentile(signed,[0,1,10,50,90,100]).tolist()
 q['iris_front_signed_clearance_nonpositive_n']=int(np.count_nonzero(signed<=0))
 axis=unit(In[:128].mean(0)-In[-128:].mean(0))
 gap=[]
 for x in In[:16*128]:
  hit,n,j,d=tc.ray_cast(Vector(x),Vector(axis),.018)
  if hit is not None and np.min(Cf[j])>=3585:gap.append(d*1e3)
 q['actual_anterior_glass_gap_mm']=np.percentile(gap,[0,1,10,50,90,100]).tolist()
 q['actual_anterior_glass_hit_n']=len(gap)
 # Actual old/native vertex IDs, all rim/contact triangle vertices still exact.
 oldcornea=tree(C,Cf);oldsc=tree(S,Sf)
 fo=s0.objects['D210 | FaceFit and folded lid margins']
 for name,x,y,f,t in [('sclera',S,Sn,Sf,oldsc),('cornea',C,Cn,Cf,oldcornea)]:
  ix=np.unique(f[[i for i,j in t.overlap(Ft)]].ravel())
  q[name+'_old_contact_vertices_exact']=bool(np.array_equal(x[ix],y[ix]))
 # Check old D28 boundary role histogram and UV displacement only with author-owned iris.
 co=s1.objects['D32 | Corneal shell '+side];tag=co.data.attributes['D28_OpticalBoundary']
 q['cornea_boundary_labels']=dict(collections.Counter(v.value for v in tag.data))
 q['cornea_material_indices_match']=all(a.value==f.material_index for a,f in zip(tag.data,co.data.polygons))
 report['side'][side]=q
print(json.dumps(report,indent=2),flush=True)
(p/'cold-qa.json').write_text(json.dumps(report,indent=2))
