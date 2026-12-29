"""Read-only, repeatable fit of immutable B hair coordinates. JSON contains no positions/topology."""
import argparse, hashlib, json, sys
from pathlib import Path
from collections import Counter
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
p=argparse.ArgumentParser()
p.add_argument('--out',required=True,type=Path)
p.add_argument('--candidate-file',type=Path)
p.add_argument('--surface',action='append',default=[])
p.add_argument('--expect-baseline',type=Path,help='Expected digest from a frozen earlier run of this script')
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]); out=a.out.resolve()
HERE=Path(__file__).resolve().parent
if out.parent!=HERE:raise ValueError('output must be inside the QA directory')
out.mkdir(exist_ok=True,mode=0o700)
basefile=Path(bpy.data.filepath);sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
rawsha=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
scene=bpy.context.scene
scale=float(scene.unit_settings.scale_length);unit=scale*1000
BASE_SURFACE=('F25 | FaceFit and folded lid margins','D22 | D22B_IntegratedCervicalSupport')
BASE_HAIR=('Chippa fibers','Chippa sparse outer fibers','Chippa root guide display')
base=[bpy.data.objects[n] for n in BASE_SURFACE]
def activate_in_memory(objs):
 stage=bpy.data.collections.new('D26 memory-only probes');scene.collection.children.link(stage)
 linked=set()
 def add(o):
  if o in linked:return
  stage.objects.link(o);linked.add(o)
  if o.parent:add(o.parent)
 for obj in objs:add(obj)
 bpy.context.view_layer.update()
if a.candidate_file:
 names=tuple(a.surface)
 if not names or len(set(names))!=len(names):raise ValueError('explicit unique skin/support names required')
 with bpy.data.libraries.load(str(a.candidate_file),link=False) as (src,dst):
  if not set(names)<=set(src.objects):raise KeyError(sorted(set(names)-set(src.objects)))
  dst.objects=list(names)
 candidate=list(dst.objects)
else:candidate=None
activate_in_memory(base+(candidate or []))
def evaluated(o):
 eo=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=eo.to_mesh()
 m.calc_loop_triangles()
 V=np.array([list(eo.matrix_world@v.co) for v in m.vertices],dtype='<f8')
 F=np.array([tuple(t.vertices) for t in m.loop_triangles],dtype='<i4')
 eo.to_mesh_clear()
 return V,F
def pack(objs):
 vf=[evaluated(o) for o in objs]
 trees=[BVHTree.FromPolygons([Vector(x) for x in v],f.tolist(),all_triangles=True) for v,f in vf]
 return vf,trees
B,T0=pack(base)
C,T1=pack(candidate) if candidate else (None,None)
def meshmark(vf,ks):return {k:{'points':len(v),'triangles':len(f),'mesh_digest':hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest()}for k,(v,f) in zip(ks,vf)}
P80=(0,.5,.95,1)
def stat(x):
 v=np.asarray(x);v=v[np.isfinite(v)]
 return dict(zip(('min','p50','p95','max'),map(float,np.quantile(v,P80)))) if len(v) else {}
def attr(arr,components,prop):
 d=np.empty(len(arr)*components,dtype='<f4');arr.foreach_get(prop,d);return d
def coords(o):
 d=o.data;P=attr(d.attributes['position'].data,3,'vector')
 ct=np.asarray([len(c.points) for c in d.curves],dtype='<i8')
 ends=np.cumsum(ct)-1;starts=np.r_[0,ends[:-1]+1]
 m=np.array(o.matrix_world,dtype='<f8');V=P.reshape((-1,3))@m[:3,:3].T+m[:3,3]
 return V,ct,starts,ends
def digest(o,V,ct,starts):
 d=o.data
 attrs={}
 for aa in d.attributes:
  if aa.data_type=='FLOAT':values=attr(aa.data,1,'value')
  elif aa.data_type=='FLOAT_VECTOR':values=attr(aa.data,3,'vector')
  else:raise ValueError('update auditor for unknown hair attribute '+aa.data_type)
  attrs[aa.name]={'domain':aa.domain,'type':aa.data_type,'hash':rawsha(values)}
 src=hashlib.sha256()
 for v in (np.array(o.matrix_world,dtype='<f8').tobytes(),ct.tobytes(),json.dumps(attrs,sort_keys=True).encode()):src.update(v)
 return {'curve_count':len(ct),'point_count':len(V),'first_cv_world_sha256':rawsha(V[starts]),'native_object_sha256':src.hexdigest(),'points_per_curve':dict(Counter(str(int(x)) for x in ct)),'attributes':attrs,
       'surface':getattr(d.surface,'name',None),'surface_uvmap':getattr(d,'surface_uv_map',None),'parent':getattr(o.parent,'name',None),'modifiers':[m.name for m in o.modifiers],'constraints':[m.name for m in o.constraints],'materials':[x.name for x in d.materials if x],
       'collections':{c.name:{'hide_render':c.hide_render,'hide_viewport':c.hide_viewport}for c in o.users_collection},
       'scenes':[s.name for s in bpy.data.scenes if o.name in s.objects],'object_hidden_render':bool(o.hide_render)}
def top(T,x):
 hits=[t.ray_cast(Vector((x.x,x.y,.4)),Vector((0,0,-1)),1.)[0]for t in T]
 Z=[v.z for v in hits if v is not None]
 return (x.z-max(Z))*unit if Z else np.nan
def near(T,x):
 t=min((tree.find_nearest(x) for tree in T),key=lambda q:q[3])
 return t[3]*unit,(x-t[0]).dot(t[1])*unit
def ray_time(T,u,vv):
 d=vv-u;l=d.length
 if l<1e-10:return np.inf,l
 hit=[res[3] for t in T if (res:=t.ray_cast(u,d/l,l))[0] is not None]
 return (min(hit) if hit else np.inf),l
def roots(T,V,starts,ends):
 result=[]
 for i,j in zip(starts,ends):
  root=Vector(V[i]);z=top(T,root);n,sign=near(T,root)
  distance=0.;exit=np.nan
  # The first deliberate root emergence if the start is below top envelope. Arc lengths measured from first CV.
  if np.isfinite(z) and z < -.02:
   for c in range(i,min(j,i+25)):
    d,s=ray_time(T,Vector(V[c]),Vector(V[c+1]))
    if np.isfinite(d):
     exit=(distance+d)*unit;break
    distance+=s
    if distance*unit>25:break
  result.append([z,n,sign,exit])
 return np.asarray(result)
def from_baseline(r):
 return {'roof_offset_mm':stat(r[:,0]),'nearest_distance_mm':stat(r[:,1]),'nearest_normal_dot_mm':stat(r[:,2]),'first_emergence_mm':stat(r[:,3]),
        'roof_no_hit':int(sum(~np.isfinite(r[:,0]))),'roof_above_1mm':int(sum(r[:,0]>1)),'roof_below_3mm':int(sum(r[:,0]<-3)),
        'eligible_buried_roots':int(sum(r[:,0]<-.02)), 'buried_without_first_emergence_in_sample':int(sum((r[:,0]<-.02)&(~np.isfinite(r[:,3]))))}
def stable_ids(mask):
 ids=np.flatnonzero(mask);return {'count':int(len(ids)),'example_indices':ids[:12].tolist()}
def root_delta(r,s):
 x=s[:,0]-r[:,0];ex=s[:,3]-r[:,3];oldnew=np.isfinite(r[:,3])&np.isfinite(s[:,3])
 return {
  'unsigned_nearest_delta_mm':stat(s[:,1]-r[:,1]),'roof_delta_mm':stat(x),'first_emergence_delta_mm':stat(ex),
  'new_1mm_air_gap':stable_ids((s[:,0]>1)&~(r[:,0]>1)),
  'new_3mm_burial':stable_ids((s[:,0]<-3)&~(r[:,0]<-3)),
  'roof_sign_switch_outside':stable_ids((r[:,0]<-.02)&(s[:,0]>.02)),
  'roof_sign_switch_inside':stable_ids((r[:,0]>.02)&(s[:,0]<-.02)),
  'formerly_seated_inside_now_buried_without_early_exit':stable_ids(np.isfinite(r[:,3])&(s[:,0]<-.02)&~np.isfinite(s[:,3])),
  'first_exit_delayed_2mm':stable_ids(oldnew&(ex>2)),
 }
def above_min(T,v,cut):
 x=top(T,v);return bool(np.isfinite(x) and x<cut)
def changed_faces():
 if C is None:return []
 # Conservative cap/drape overlap boxes. Exact same (vertex index-independent, winding-independent)
 # triangle geometry in both revisions is omitted only if the duplicate counts are also equal.
 def tris(L):
  D={}
  for V,F in L:
   for tri in F:
    x=V[tri];k=tuple(tuple(v) for v in sorted(x.tolist()))
    if k not in D:D[k]=[0,x]
    D[k][0]+=1
  return D
 e1,e2=tris(B),tris(C)
 rev={k for k in e1.keys()|e2.keys() if e1.get(k,[0])[0]!=e2.get(k,[0])[0]}
 pts={}
 for k in rev:
  g=e1[k][1] if k in e1 else e2[k][1];x,y,z=np.mean(g,axis=0)
  code=(int(x>=0),int(y>=0),int(z>=.04))
  pts.setdefault(code,[]).extend(g)
 return [(np.min(g,axis=0),np.max(g,axis=0)) for g in pts.values()]
boxes=changed_faces()
def spatial_segments(V,starts,ends):
 if not boxes:return {'eligible_tested':0,'new_distal_crossing_curves':stable_ids(np.zeros(len(starts),dtype=bool)),'changed_mesh_triangle_boxes':0}
 valid=np.ones(len(V)-1,dtype=bool);valid[ends[:-1]]=False
 mn=np.minimum(V[1:],V[:-1]);mx=np.maximum(V[1:],V[:-1]);f=np.zeros(len(valid),dtype=bool)
 for l,h in boxes:f|=np.all((mn<=h)&(mx>=l),axis=1)
 ix=np.flatnonzero(f&valid)
 before=after=0;new=set();removed=set();sample=[]
 accumulated=np.r_[0.,np.cumsum(np.linalg.norm(V[1:]-V[:-1],axis=1))]
 for j in ix:
  c=int(np.searchsorted(starts,j,side='right')-1);u=Vector(V[j]);v=Vector(V[j+1]);t0,_=ray_time(T0,u,v);t1,_=ray_time(T1,u,v)
  b,e=np.isfinite(t0),np.isfinite(t1);before+=int(b);after+=int(e)
  # Exclude the intended initial skin exit. Count new centerline crossings after first 15 mm.
  arc=(accumulated[j]-accumulated[starts[c]])*unit
  if e and not b and arc>15:
   new.add(c)
   if len(sample)<12:sample.append([c,int(j-starts[c])])
  if b and not e and arc>15:removed.add(c)
 return {'eligible_tested':int(len(ix)),'hits_B':before,'hits_candidate':after,'changed_mesh_triangle_boxes':len(boxes),
    'new_distal_crossing_curves':{'count':len(new),'example_indices':sorted(new)[:12]},'removed_distal_crossing_curves':{'count':len(removed),'example_indices':sorted(removed)[:12]},
    'new_distal_crossing_index_pairs':sample}
doc={'schema':'D26-GROOM-FIT-1','units_mm_per_scene_unit':unit,'blender':bpy.app.version_string,'baseline_file_sha256':sha(basefile),
     'baseline_surfaces':meshmark(B,BASE_SURFACE),'candidate_file_sha256':sha(a.candidate_file) if candidate else None,
     'candidate_surfaces':meshmark(C,a.surface) if candidate else {},'legacy_layers':{},
     'limits':{'gap_mm':1,'burial_mm':3,'early_exit_delay_mm':2,'signed_height_deadband_mm':.02,'segment_start_arc_ceiling_mm':25,'distal_begin_mm':15,
        'method':'fixed first CV, closest evaluated triangle and independent +Z roof height; root emergence and region crossings use consecutive CV axis rays, not full fibers, caps, closed-solid inclusion, or animation. Metrics do not certify identity or aesthetic fit.'}}
fail=[]
for name in BASE_HAIR:
 o=bpy.data.objects[name];V,ct,starts,ends=coords(o)
 old=roots(T0,V,starts,ends)
 yy=V[starts,1]*unit
 zones={'anterior_part':yy<-20,'crown_part':(yy>=-20)&(yy<40),'posterior_part':yy>=40}
 layer={'digest':digest(o,V,ct,starts),'baseline':from_baseline(old),
        'baseline_regions':{n:{'n':int(q.sum()),'roof':stat(old[q,0]),'exit':stat(old[q,3])}for n,q in zones.items()}}
 if candidate:
  v=roots(T1,V,starts,ends);layer['candidate']=from_baseline(v);layer['same_world_probe_delta']=root_delta(old,v)
  layer['candidate_regions']={n:{'n':int(q.sum()),'roof':stat(v[q,0]),'exit':stat(v[q,3]),
       'new_1mm_air_gap':int(sum(q&(v[:,0]>1)&~(old[:,0]>1))),
       'new_3mm_burial':int(sum(q&(v[:,0]<-3)&~(old[:,0]<-3))),
       'exit_delayed_2mm':int(sum(q&np.isfinite(old[:,3])&np.isfinite(v[:,3])&((v[:,3]-old[:,3])>2)))}for n,q in zones.items()}
  flags=layer['same_world_probe_delta']
  if name!=BASE_HAIR[2]:
   layer['segments']=spatial_segments(V,starts,ends)
   checks=['new_1mm_air_gap','new_3mm_burial','formerly_seated_inside_now_buried_without_early_exit','first_exit_delayed_2mm']
   for key in checks:
    if flags[key]['count']:fail.append([name,key,flags[key]['count']])
   if layer['candidate']['roof_no_hit']:fail.append([name,'roof_no_hit',layer['candidate']['roof_no_hit']])
   if layer['segments']['new_distal_crossing_curves']['count']:fail.append([name,'new_distal_crossing_curves',layer['segments']['new_distal_crossing_curves']['count']])
 doc['legacy_layers'][name]=layer
 if a.expect_baseline:
  prior=json.loads(a.expect_baseline.read_text())
  assert prior['baseline_file_sha256']==doc['baseline_file_sha256']
  assert prior['baseline_surfaces']==doc['baseline_surfaces']
  assert prior['legacy_layers'][name]['digest']==layer['digest']
  assert prior['legacy_layers'][name]['baseline']==layer['baseline']
doc['groom_geometric_gate']='FIT' if candidate and not fail else 'NOT VERIFIED'
doc['flags']=fail if candidate else [['all','candidate_not_yet_frozen',0]]
doc['geometry_serialized']=False
(out/'groom-summary.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2))
print('COMPLETE_GROOM_PROBE',doc['groom_geometric_gate'])
