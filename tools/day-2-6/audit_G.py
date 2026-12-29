"""Reopen G native meshes and compare sections, topological closure and actual surface geometry.
blender -b --disable-autoexec anatomy_G.blend -P audit_G.py -- output-directory
No source media, no file mutations.
"""
import bpy,json,sys,math,collections,numpy as np,hashlib
from pathlib import Path
from mathutils.bvhtree import BVHTree
p=Path(sys.argv[-1]); D=json.loads((p/'G-geometry-index.json').read_text())
S=next(s for s in bpy.data.scenes if s.name.startswith('11 |'))
assert len(bpy.data.scenes)==13 and bpy.context.window.scene==S
F0=S.objects[D['baseline_face']];S0=S.objects[D['baseline_support']]
face_guard=sorted(set(range(len(F0.data.vertices)))-{i for i,a in enumerate(D['face_source_v']) if a[2]>55.})
FF2=[o for o in S.objects if 'Head F25 |' in o.name]
pairs={int(k):int(v) for k,v in D['paired_support_to_face_index'].items()}
def capture(o,S):
 bpy.context.window.scene=S;bpy.context.view_layer.update();b=o.evaluated_get(bpy.context.evaluated_depsgraph_get());d=b.data
 v=np.array([list((b.matrix_world@x.co)*1000.) for x in d.vertices]); t=[tuple(p.vertices) for p in d.polygons]
 return v,t,BVHTree.FromPolygons(v/1000.,t,all_triangles=True),b
def count_edges(t):
 e=collections.defaultdict(list)
 for i,p in enumerate(t):
  for a,b in zip(p,p[1:]+p[:1]):e[tuple(sorted((a,b)))].append((i,a<b))
 return e
def nface(v,t):
 u=v[np.asarray(t)];n=np.cross(u[:,1]-u[:,0],u[:,2]-u[:,0]);return n,u
def topo(q):
 v,t,tr,_=q;e=count_edges(t);N,V=nface(v,t);VV=[set(p) for p in t]
 non=[(i,j) for i,j in tr.overlap(tr) if i<j and not(VV[i]&VV[j])]
 return {'vertices':len(v),'faces':len(t),'boundary_edges':sum(len(z)==1 for z in e.values()),'twisted_and_non_manifold':sum(len(z)>2 or (len(z)==2 and z[0][1]==z[1][1]) for z in e.values()),
  'self_nonincident_intersections':len(non),'self_examples':non[:10], 'min_area_mm2':float(np.linalg.norm(N,axis=1).min()/2.)}
def roof(tr,x,y):
 h,n,i,d=tr.ray_cast((x/1000.,y/1000.,.37),(0,0,-1),.6)
 return h.z*1000. if h else None
def axislines(v,t,ax,val):
 vr=v[np.asarray(t)];d=vr[:,:,ax]-val; mask=(d.min(axis=1)<=0)&(d.max(axis=1)>=0);lines=[]
 for q,s in zip(vr[mask],d[mask]):
  cr=[]
  for i in range(3):
   j=i-1
   if abs(s[i])<1e-8:cr.append(q[i])
   if s[i]*s[j]<0:cr.append(q[i]+s[i]/(s[i]-s[j])*(q[j]-q[i]))
  if len(cr)==2:lines.append([x.tolist() for x in cr])
 return lines
def discontinuities(F,A):
 f,pf,_,_=F;a,pa,_,_=A;ef,ea=count_edges(pf),count_edges(pa); nf,na=nface(f,pf)[0],nface(a,pa)[0]
 vals=[]
 for (i,j),q in ea.items():
  if i not in pairs or j not in pairs:continue
  if len(q)!=1:continue
  k,l=pairs[i],pairs[j];w=ef.get(tuple(sorted((k,l))),[])
  assert len(w)==1
  tb=nf[w[0][0]];ts=na[q[0][0]];z=min(a[i,2],a[j,2]);oldz=min(A0[0][i,2],A0[0][j,2]);deg=float(np.degrees(np.arccos(np.clip(tb@ts/np.linalg.norm(tb)/np.linalg.norm(ts),-1,1))))
  vals.append({'support_edge':[i,j],'face_edge':[k,l],'rim_projection_mm':((a[i]+a[j])/2.).tolist(),'min_old_z_mm':oldz,'min_new_z_mm':z,'true_normal_dihedral_deg':deg})
 return sorted(vals,key=lambda q:q['support_edge'])
def global_stats(F,A):
 f,pf,ft,_=F;a,pa,at,_=A
 out={};Nv,Tri=nface(a,pa);area=np.linalg.norm(Nv,axis=1)/2;cos=Nz=Nv[:,2]/(2*area)
 high=Tri[:,:,2].mean(1)>72.;basepart={'original_xyz_mm':np.array(D['support_source_v'])}
 for t1 in [.965,.985,.995]:
  valid=high & (cos>=t1);out[f'near_level_{t1}_faces']=int(valid.sum());out[f'near_level_{t1}_area_mm2']=float(area[valid].sum())
 out['all_crown_triangles_over_mean72mm']=int(np.sum(high))
 out['apex_world_xyz_mm']=max(a.tolist()+f.tolist(),key=lambda v:v[2]);out['bounds_XYZ_head_shoulder_mm']=[np.minimum(np.min(f,axis=0),np.min(a,axis=0)).tolist(),np.maximum(np.max(f,axis=0),np.max(a,axis=0)).tolist()];out['max_rim_gap_mm']=max(float(np.linalg.norm(a[i]-f[j])) for i,j in pairs.items())
 tmp=ft.overlap(at);q=[]
 for i,j in tmp:
  v1,v2=pf[i],pa[j];m=min(np.linalg.norm(f[x]-a[y]) for x in v1 for y in v2);
  if m>2e-5:q.append((i,j))
 out['interobject_nonshared_vertex_triangle_intersections']=len(q);out['interobject_examples']=q[:10]
 seams=discontinuities(F,A);out['paired_rim_edges']=seams
 out['seam_max_median_deg']={}
 for h in [55,65,75]:
  q=[v['true_normal_dihedral_deg'] for v in seams if v['min_old_z_mm']>=h]
  out['seam_max_median_deg'][str(h)]={'n':len(q),'median':float(np.median(q)), 'max':float(max(q))}
 # Same ray locations throughout; measure longest near-horizontal z span along sagittal and coronal.
 def cast2(x,y):
  return max([v for t in (ft,at) if (v:=roof(t,x,y)) is not None],default=None)
 def profile(x0,kind):
  val=np.arange(-65.,112.,.5) if kind=='sag' else np.arange(-82.,83.,.5)
  z=[cast2(x0,v) if kind=='sag' else cast2(v,x0) for v in val]
  seq=[];cur=0
  for i,zz in enumerate(z[:-1]):
   ww=z[i+1]; match=zz is not None and ww is not None and min(zz,ww)>77 and abs(zz-ww)<=.05
   cur=cur+1 if match else 0;seq.append(cur)
  a=[]
  for vv,ww in zip(val,z):
   if ww is not None:a.append([float(vv),ww])
  return {'longest_1_in_10_level_span_mm':max(seq,default=0)*.5,'curve':a}
 out['profiles']={k:{str(g):profile(g,k) for g in ([-32,0,32] if k=='sag' else [-12,0,20,45])} for k in ['sag','cor']}
 return out
Finit=capture(F0,S);A0=capture(S0,S)
results={'sha256':hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest(),'source_sha':D['base_sha'],'input_scenes_preserved_count':11,'unpacked_no_linked_data':not bpy.data.images and not bpy.data.libraries and not bpy.data.texts, 'baseline_scene':S.name,'baseline':{'face':topo(Finit),'support':topo(A0),'global':global_stats(Finit,A0)}}
sectionset={}
for q,FC,AC in [('base',Finit,A0)]:
 sectionset[q]={str(a)+'='+str(b):{k:axislines(v[0],v[1],a,b) for k,v in [('face',FC),('support',AC)]} for a,b in [(0,0.),(0,-35.),(0,35.),(1,-12.),(1,20.),(1,45.),(2,77.),(2,86.)]}
for q in ('G1','G2'):
 a=D[q];sc=bpy.data.scenes[a['scene']];FO=sc.objects[a['face_object']];SO=sc.objects[a['support_object']]
 for x in FF2:assert sc.objects[x.name] is x
 b=capture(FO,sc);c=capture(SO,sc)
 dd=np.linalg.norm(b[0]-Finit[0],axis=1);ds=np.linalg.norm(c[0][:len(A0[0])]-A0[0],axis=1)
 fv=b[0];sv=c[0]
 assert np.max(np.abs(fv-np.asarray(a['face_v'])))<3e-5, q
 assert np.max(np.abs(sv-np.asarray(a['s_v'])))<3e-5, q
 assert np.max(dd[np.asarray(D['face_source_v'])[:,2]<=55.0])==0, q
 assert np.max(ds[np.asarray(D['support_source_v'])[:,2]<=55.0])<8e-6, q
 color_sources=[F0.data.color_attributes['Color'],S0.data.color_attributes['Color']]
 new_colors=[FO.data.color_attributes['Color'],SO.data.color_attributes['Color']]
 exact_orig=[]
 for old,z in zip(color_sources,new_colors):
  x=np.array([list(t.color) for t in old.data]);y=np.array([list(t.color) for t in z.data][:len(x)]);exact_orig.append(float(np.max(np.abs(x-y))))
 results[q]={'scene':sc.name,'face':topo(b),'support':topo(c),'global':global_stats(b,c),
  'identical_face_object_to_F2':FO is F0,'face_old_IDs_changed':list(map(int,np.flatnonzero(dd>1e-6))),
  'support_old_IDs_changed':list(map(int,np.flatnonzero(ds>1e-6))),
  'face_max_delta_mm':float(dd.max()),'support_max_delta_mm':float(ds.max()),
  'FACE_Z_le_55_max_delta_mm':float(np.max(dd[np.array(D['face_source_v'])[:,2]<=55.])),
  'SUPPORT_Z_le_55_max_delta_mm':float(np.max(ds[np.array(D['support_source_v'])[:,2]<=55.])),
  'face_polygons_identical':b[1]==Finit[1],'ocular_objects_identical':[x.name for x in FF2],
  'UV_layers_all':[list(x.data.uv_layers.keys()) for x in [F0,S0,FO,SO]],'original_vertex_color_max_delta':[float(x) for x in exact_orig],
  'support_material_slots_match':list(SO.data.materials)==list(S0.data.materials),'face_material_slots_match':list(FO.data.materials)==list(F0.data.materials)}
 sectionset[q]={str(a)+'='+str(v):{k:axislines(u[0],u[1],a,v) for k,u in [('face',b),('support',c)]} for a,v in [(0,0.),(0,-35.),(0,35.),(1,-12.),(1,20.),(1,45.),(2,77.),(2,86.)]}
(p/'G-audit.json').write_text(json.dumps(results,indent=2,ensure_ascii=False,default=lambda v:v.item()));(p/'G-section-lines.json').write_text(json.dumps(sectionset,separators=(',',':'),ensure_ascii=False))
for q in ('baseline','G1','G2'):
 r=results[q];s=r['global'];print(q,'apex',s['apex_world_xyz_mm'],'areas',[(k,v) for k,v in s.items() if 'near_level' in k],'max gap',s['max_rim_gap_mm'], 'intersection outside seam',s['interobject_nonshared_vertex_triangle_intersections'],'angles',s['seam_max_median_deg'],flush=True)
 print(q,r['face'],r['support'],flush=True)
 if q!='baseline':print('face old delta',len(r['face_old_IDs_changed']),r['face_max_delta_mm'],'support delta',len(r['support_old_IDs_changed']),r['support_max_delta_mm'],'max color delta',r['original_vertex_color_max_delta'],flush=True)
 print('level runs',[(k,{key:w['longest_1_in_10_level_span_mm'] for key,w in rr.items()}) for k,rr in s['profiles'].items()],flush=True)
