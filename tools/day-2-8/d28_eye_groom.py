"""D28 strict optical/rim/groom diagnostic. Never saves edits or exports geometry coordinates."""
import argparse, hashlib, json, math, sys
from pathlib import Path
from collections import Counter
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,required=True)
p.add_argument('--scene',default='12 | Crown • Whole-head integration')
p.add_argument('--collection',help='Evaluate this exact disconnected collection in a temporary scene without saving')
p.add_argument('--face',default='D26 | FaceFit and folded lid margins')
p.add_argument('--support',default='D26 | Cranial vault and cervical support')
p.add_argument('--prefix',default='D26 | ')
p.add_argument('--eye',action='append',default=[],help='Override role.side=exact object name')
p.add_argument('--target-camera',help='Read exact camera position into extra ray probe')
p.add_argument('--legacy-file',type=Path)
p.add_argument('--shared-ray-reference',type=Path,help='Exact D27 export; test both versions on baseline-selected identical rays')
p.add_argument('--render',action='store_true')
p.add_argument('--view',action='append',default=[])
p.add_argument('--probe-view',action='append',default=[],help='compute only named camera angles')
p.add_argument('--spp',type=int,default=24)
p.add_argument('--sparse-overlay',action='store_true',help='requires explicit underlying-eye pass by caller')
p.add_argument('--approved-source-sha',help='Required only for the opt-in render, after reviewed clean-eye pass')
a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
out=a.out.resolve()
if out.parent!=Path(__file__).resolve().parent:raise ValueError('write only into the QA dir')
out.mkdir(exist_ok=True,mode=0o700)
if a.collection:
 source=bpy.data.scenes.new('QA in-memory | '+a.collection)
 source.collection.children.link(bpy.data.collections[a.collection])
 source.unit_settings.scale_length=1.0
else:source=bpy.data.scenes[a.scene]
bpy.context.window.scene=source
bpy.context.view_layer.update()
unit=source.unit_settings.scale_length*1000
def named(n):return source.objects[n]
oc_names=dict(x.split('=',1) for x in a.eye)
def eobjects(s):
 return {k:named(oc_names.get(k+'.'+s,a.prefix+label+' '+s)) for k,label in [('sclera','Scleral volume'),('cornea','Corneal shell'),('iris','Iris diaphragm'),('pupil','Pupil baffle')]}
face=named(a.face);support=named(a.support);eyes={s:eobjects(s) for s in 'LR'}
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def mesh(o,ev=False):
 q=o.evaluated_get(bpy.context.evaluated_depsgraph_get()) if ev else o
 me=q.to_mesh() if ev else q.data
 me.calc_loop_triangles()
 v=np.array([list(q.matrix_world@x.co) for x in me.vertices],dtype='<f8')
 f=np.array([tuple(t.vertices) for t in me.loop_triangles],dtype='<i4')
 if ev:q.to_mesh_clear()
 return v,f
def tree(vf):return BVHTree.FromPolygons([Vector(v) for v in vf[0]],vf[1].tolist(),all_triangles=True)
def mark(vf):return hashlib.sha256(vf[0].tobytes()+vf[1].tobytes()).hexdigest()
S=mesh(face,True);skin=tree(S)
E={s:{k:mesh(o,True) for k,o in d.items()}for s,d in eyes.items()}
T={s:{k:tree(vf) for k,vf in d.items()}for s,d in E.items()}
face_objects={f'ChippaCosmetic_{band}_Lash_{s}':(60,6,'lash-D') for band in ('upper','lower')for s in 'LR'}
face_objects.update({f'ChippaCosmetic_RootLiner_{s}':(0,0,'liner-D') for s in 'LR'})
face_objects['Brows • broader freely editable fibers']=(30,5,'natural-brow')
face_objects.update({f'ChippaCosmetic_BrowDensity_{s}':(42,6,'brow-density')for s in 'LR'})
face_objects.update({f'ChippaCosmetic_BrowBody_{s}':(0,0,'brow-body')for s in 'LR'})
face_objects['Upper lashes • optional lifted fibers']=(40,5,'optional-lashes')
face_objects.update({f'Optional soft upper liner {i}':(0,0,'optional-liner')for i in range(2)})
if a.legacy_file:
 req=tuple(face_objects)
 with bpy.data.libraries.load(str(a.legacy_file),link=False) as (src,dst):
  if not set(req)<=set(src.objects):raise ValueError(sorted(set(req)-set(src.objects)))
  dst.objects=list(req)
 layers=dict(zip(req,dst.objects))
else:layers={n:bpy.data.objects[n] for n in face_objects}
def stable(v):
 q=np.asarray(v);return dict(zip(('min','p50','p95','max'),map(float,np.quantile(q,[0,.5,.95,1])))) if len(q) else {}
def side(x):return 'L' if x>=0 else 'R'
def most_front(A,start,direction,distance):
 d=[(t.ray_cast(start,direction,distance),k) for k,t in A.items()]
 z=[(h[3],k) for h,k in d if h[0] is not None]
 return min(z) if z else (None,'none')
report={'source_sha256':digest(Path(bpy.data.filepath)),'scene':source.name,'unit_mm':unit,'Blender':bpy.app.version_string,
 'mesh_digests':{'carrier':mark(S),'support':mark(mesh(support,True)),**{f'{s} {label}':mark(vf) for s,d in E.items() for label,vf in d.items()}},
 'contact':{},'pupil_geometry':{},'scalp_tested':False}
legacy_trees={}
for n,o in layers.items():
 stride,ring,label=face_objects[n]
 V,F=mesh(o);groom=tree((V,F));legacy_trees[n]=groom;cmp=V.reshape((-1,stride//ring,ring,3)).mean(axis=2) if stride else None
 pts=cmp[:,0,:] if stride else V
 c_o={'kind':label,'digest':mark((V,F)),'samples':len(pts),'parent':getattr(o.parent,'name',None),'modifiers':[m.name for m in o.modifiers],'constraints':[c.name for c in o.constraints],
     'collection_names':[c.name for c in o.users_collection],'in_candidate_scene':n in source.objects}
 near=[];sg=[];dep=[];owner=[];exposed=[];bp=[]
 for i,pt in enumerate(pts):
  q=Vector(pt);u,nm,_,ds=skin.find_nearest(q)
  near.append(ds*unit);sg.append((q-u).dot(nm)*unit)
  ray=Vector((q.x,-.4,q.z));direction=Vector((0,1,0))
  d,k=most_front({'skin':skin,**T[side(q.x)]},ray,direction,.8)
  owner.append(k)
  if d is not None:
   dd=(q.y-(-.4+d))*unit;dep.append(dd)
   if dd<-.02:exposed.append(i)
   if dd>.02:bp.append(i)
 c_o.update(nearest_skin_mm=stable(near),signed_local_skin_mm=stable(sg),depth_from_first_hit_mm=stable(dep),
            first_hit_owners=dict(Counter(owner)),in_front_by_002mm=len(exposed),behind_by_002mm=len(bp))
 if not label.startswith('brow') and label!='natural-brow':
  physical={}
  for tag,T0 in T.items():
   for k in ('cornea','sclera','iris','pupil'):
    pairs=groom.overlap(T0[k])
    physical[f'{tag}.{k}']={'pairs':len(pairs),'stable_component_or_vertex_indices':sorted({int(F[i][0]//stride if stride else F[i][0]) for i,j in pairs})[:64]}
  c_o['triangle_overlap']=physical
 if stride and 'lash' in label:
  exit_events=[];zero=[];hidden=[]
  for i,strand in enumerate(cmp):
   ray_side=side(strand[0,0]);Opt=T[ray_side];true_hits=Counter();cut=[]
   for j,(u,vv) in enumerate(zip(strand,strand[1:])):
    l=Vector(u);d=Vector(vv)-l
    if d.length>1e-9:
     for key,tr in {'skin':skin,**Opt}.items():
      if tr.ray_cast(l,d.normalized(),d.length)[0] is not None:
       true_hits[key]+=1
       if key=='skin':cut.append(j)
   if true_hits:exit_events.append({'curve':i,'count':dict(true_hits),'skin_segments':cut})
   else:zero.append(i)
  c_o['segment_events']=exit_events
  c_o['strands_no_axis_hits']=zero
 report['contact'][n]=c_o
# Track real mesh boundary components and nearest interface by named optical body.
edges=Counter(tuple(sorted((int(f[i]),int(f[(i+1)%3])))) for f in S[1] for i in range(3))
graph={}
for e,count in edges.items():
 if count==1:
  u,v=e;graph.setdefault(u,set()).add(v);graph.setdefault(v,set()).add(u)
rim_points={}
left=set(graph)
while left:
 start=left.pop();member={start};queue=[start]
 while queue:
  z=queue.pop()
  add=graph[z]&left;left-=add;member|=add;queue.extend(add)
 q=S[0][sorted(member)]
 if all(len(graph[z])==2 for z in member) and np.all((q[:,2]>.019)&(q[:,2]<.036)&(abs(q[:,0])>.014)&(abs(q[:,0])<.055)):
  ss=side(float(q[:,0].mean()))
  rim_points[ss]=(sorted(member),q)
report['folded_aperture']={}
for ss,(ids,q) in rim_points.items():
 rel=[Vector(x) for x in q]
 rec={'native_rim_vertex_count':len(rel),'rim_vertex_id_digest':hashlib.sha256(np.array(ids,dtype='<i4').tobytes()).hexdigest(),'rim_positions_digest':hashlib.sha256(q.tobytes()).hexdigest()}
 for key,t in T[ss].items():
  rec[key+'_nearest_mm']=stable([t.find_nearest(pt)[3]*unit for pt in rel])
 report['folded_aperture'][ss]=rec
report['original_geometry_interface']={}
for ss,ts in T.items():
 scene_pairs={}
 for name,ht in ts.items():
  ov=skin.overlap(ht)
  rec={'triangle_pairs':len(ov),'unique_skin_triangles':len({i for i,j in ov})}
  if ov and ss in rim_points:
   nearby=rim_points[ss][1]
   fids=sorted({i for i,j in ov})
   cent=S[0][S[1][fids]].mean(axis=1)
   rec['skin_triangle_centroid_to_fold_mm']=stable(np.linalg.norm(cent[:,None,:]-nearby[None,:,:],axis=2).min(axis=1)*unit)
  scene_pairs['skin × '+name]=rec
 for x,y in [('cornea','sclera'),('cornea','iris'),('cornea','pupil'),('sclera','iris'),('sclera','pupil'),('iris','pupil')]:
  scene_pairs[x+' × '+y]={'triangle_pairs':len(ts[x].overlap(ts[y]))}
 report['original_geometry_interface'][ss]=scene_pairs
angles={'front':0,'plus35':35,'minus35':-35,'minus63':-63,'plus72':72}
positions={tag:(.575*math.sin(math.radians(ang)),-.575*math.cos(math.radians(ang)),.043)for tag,ang in angles.items()}
if a.target_camera:positions['target_pose']=tuple(named(a.target_camera).matrix_world.translation)
if a.probe_view:positions={k:positions[k] for k in a.probe_view}
density=39
ray_layers={'D_lashes':[n for n,x in face_objects.items() if x[2]=='lash-D'],
            'D_liner':[n for n,x in face_objects.items() if x[2]=='liner-D'],
            'optional_legacy_liner':[n for n,x in face_objects.items() if x[2]=='optional-liner'],
            'natural_brow':[n for n,x in face_objects.items() if x[2]=='natural-brow']}
for view,xyz in positions.items():
 vcam=Vector(xyz);r={}
 for ss in 'LR':
  data=E[ss]['pupil'][0];ctr=Vector(np.mean(data,axis=0));axis=(ctr-vcam).normalized();e1=axis.cross(Vector((0,0,1))).normalized();e2=e1.cross(axis).normalized()
  def project(pt):
   d=Vector(pt)-vcam;t=axis.dot(ctr-vcam)/axis.dot(d)
   q=vcam+t*d-ctr;return q.dot(e1),q.dot(e2)
  qp=np.array([project(pt) for pt in data]);base=qp.min(axis=0);top=qp.max(axis=0);state=Counter();gate=Counter();cross_clear=0
  occluders={key:Counter() for key in ray_layers};seen_legacy=Counter()
  for X in np.linspace(base[0],top[0],density):
   for Y in np.linspace(base[1],top[1],density):
    direction=(ctr+float(X)*e1+float(Y)*e2-vcam).normalized()
    alone=T[ss]['pupil'].ray_cast(vcam,direction,2)
    if alone[0] is None:continue
    d,k=most_front({'skin':skin,**{name:obj for name,obj in T[ss].items() if name!='cornea'}},vcam,direction,2)
    state[k]+=1
    iris=T[ss]['iris'].ray_cast(vcam,direction,2)
    central=np.linalg.norm((np.array((X,Y))-(base+top)*.5)/((top-base)*.5))<=.70
    if central and (iris[0] is None or iris[3]>alone[3]):
     gate[k]+=1
     if T[ss]['cornea'].ray_cast(vcam,direction,2)[0] is not None:cross_clear+=1
     for label,names in ray_layers.items():
      g,who=most_front({n:legacy_trees[n] for n in names},vcam,direction,2)
      if g is not None:
       seen_legacy[label]+=1
       if d is None or g<d-0.00002:occluders[label][k]+=1
  r[ss]={'valid_baffle_target_rays':sum(state.values()),'first_opaque_owner_no_refraction':dict(state),'central_bore_iris_cleared_q':dict(gate),
         'central_bore_visible_ratio':gate['pupil']/sum(gate.values()) if gate else None,'central_bore_rays_cross_glass':cross_clear,
         'legacy_flow_intercept':dict(seen_legacy),'legacy_in_front_of_first_opaque':{key:dict(q) for key,q in occluders.items()}}
  if ss in rim_points:
   start=min(rim_points[ss][0]);ids=[start];prev=start;next_i=min(graph[start])
   while next_i!=start:
    ids.append(next_i);prev,next_i=next_i,next(iter(graph[next_i]-{prev}))
   polygon=np.array([project(S[0][j]) for j in ids])
   polylines=list(zip(polygon,np.roll(polygon,-1,axis=0)))
   def inside(x,y):
    return bool(sum((r[1]>y)!=(t[1]>y) and x<(t[0]-r[0])*(y-r[1])/(t[1]-r[1])+r[0] for r,t in polylines)%2)
   dimlo=polygon.min(axis=0);dimhi=polygon.max(axis=0)
   opaque=Counter();native=Counter();ovflow={k:Counter() for k in ray_layers}
   for X in np.linspace(dimlo[0],dimhi[0],29):
    for Y in np.linspace(dimlo[1],dimhi[1],29):
     if not inside(X,Y):continue
     direct=(ctr+float(X)*e1+float(Y)*e2-vcam).normalized()
     dd,typ=most_front({'skin':skin,**{n:t for n,t in T[ss].items() if n!='cornea'}},vcam,direct,2)
     opaque[typ]+=1
     dz,lab=most_front({'skin':skin,**T[ss]},vcam,direct,2);native[lab]+=1
     for k,names in ray_layers.items():
      g,who=most_front({n:legacy_trees[n] for n in names},vcam,direct,2)
      if g is not None and (dd is None or g<dd-.00002):ovflow[k][typ]+=1
   r[ss]['projected_fold_boundary_samples']={'count':sum(opaque.values()),'first_with_glass':dict(native),'first_without_glass':dict(opaque),'legacy_intervenes':{k:dict(v) for k,v in ovflow.items()}}
 report['pupil_geometry'][view]=r
if a.shared_ray_reference:
 legacy_roles={'sclera':'Scleral volume','cornea':'Corneal shell','iris':'Iris diaphragm','pupil':'Pupil baffle'}
 req=('D27 | FaceFit and folded lid margins',)+tuple('D27 | '+name+' '+s for s in 'LR' for name in legacy_roles.values())
 with bpy.data.libraries.load(str(a.shared_ray_reference),link=False) as (src,dst):
  if not set(req)<=set(src.objects):raise ValueError(sorted(set(req)-set(src.objects)))
  dst.objects=list(req)
 pair_ob=dict(zip(req,dst.objects))
 tc=bpy.data.collections.new('D28 shared rays no-save native baseline');source.collection.children.link(tc)
 for o in pair_ob.values():tc.objects.link(o)
 bpy.context.view_layer.update()
 bskin=tree(mesh(pair_ob[req[0]],True))
 Vb={s:{k:mesh(pair_ob['D27 | '+n+' '+s],True) for k,n in legacy_roles.items()}for s in 'LR'}
 Tb={s:{k:tree(v) for k,v in d.items()}for s,d in Vb.items()}
 report['shared_rays_baseline_sha256']=digest(a.shared_ray_reference); dest={}
 for view,xyz in positions.items():
  oo={}
  for ss in 'LR':
   cam=Vector(xyz);pts=Vb[ss]['pupil'][0];ctr=Vector(np.mean(pts,axis=0));axis=(ctr-cam).normalized()
   e1=axis.cross(Vector((0,0,1))).normalized();e2=e1.cross(axis).normalized()
   ab=[]
   for pt in pts:
    d=Vector(pt)-cam;q=cam+d*(axis.dot(ctr-cam)/axis.dot(d))-ctr
    ab.append((q.dot(e1),q.dot(e2)))
   pp=np.array(ab);lo=pp.min(axis=0);hi=pp.max(axis=0)
   records=Counter()
   for u in np.linspace(lo[0],hi[0],density):
    for v in np.linspace(lo[1],hi[1],density):
     uv=np.asarray([u,v]);q=(hi+lo)*.5
     if np.linalg.norm((uv-q)/((hi-lo)*.5))>.70:continue
     direction=(ctr+float(u)*e1+float(v)*e2-cam).normalized()
     pp=Tb[ss]['pupil'].ray_cast(cam,direction,2);ir=Tb[ss]['iris'].ray_cast(cam,direction,2)
     if pp[0] is None or (ir[0] is not None and ir[3]<pp[3]):continue
     d1,k0=most_front({'skin':bskin,**{k:v for k,v in Tb[ss].items()if k!='cornea'}},cam,direction,2)
     d2,k1=most_front({'skin':skin,**{k:v for k,v in T[ss].items()if k!='cornea'}},cam,direction,2)
     records[k0+' -> '+k1]+=1
   oo[ss]={'total_exact_baseline_rays':sum(records.values()),'first_opaque_transition':dict(records)}
  dest[view]=oo
 report['shared_rays']=dest
report['notes']=['Local normal is diagnostic, not global inside. Baffle ray is an opaque geometry probe and omits refraction and material effects. Hard side may naturally occlude far eye. No photographic claim. No scalp or liner in any render.']
(out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print('CONTACT_PREP_COMPLETE',flush=True)
if not a.render:sys.exit(0)
s=bpy.data.scenes.new('D27 eye diagnostic / unsaved')
R=s.render;R.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=a.spp;s.cycles.seed=14;s.cycles.max_bounces=12;s.cycles.transmission_bounces=12;s.cycles.transparent_max_bounces=8;s.cycles.use_denoising=False
R.threads_mode='FIXED';R.threads=2;R.resolution_percentage=100;R.image_settings.file_format='PNG'
R.use_compositing=False;s.view_settings.view_transform='AgX';s.view_settings.exposure=0
world=bpy.data.worlds.new('D27 ambient / unsaved');world.use_nodes=True
world.node_tree.nodes.get('Background').inputs[0].default_value=(.32,.36,.43,1);s.world=world
def link_copy(o,material=None):
 cp=o.copy();cp.hide_render=False;s.collection.objects.link(cp)
 if material:
  cp.data=o.data.copy();cp.data.materials.clear();cp.data.materials.append(material)
  for f in cp.data.polygons:f.material_index=0
 return cp
def mat(n,col):
 m=bpy.data.materials.new(n);m.use_nodes=True
 node=m.node_tree.nodes.get('Principled BSDF');node.inputs['Base Color'].default_value=col+(1,);node.inputs['Roughness'].default_value=.92
 return m
M={k:mat('D28 diagnostic '+k,v) for k,v in
  {'skin':(.43,.43,.43),'sclera':(.64,.64,.64),'iris':(.29,.29,.29),'pupil':(.095,.095,.095)}.items()}
opt_native=[link_copy(o) for o in (face,support,*[o for d in eyes.values() for o in d.values()])]
opt_matte=[link_copy(o,M['skin']) for o in (face,support)]+[link_copy(o,M[k])for d in eyes.values() for k,o in d.items() if k in M]
def look(n,data,pos,target):
 o=bpy.data.objects.new(n,data);s.collection.objects.link(o);o.location=pos;o.rotation_euler=(Vector(target)-Vector(pos)).to_track_quat('-Z','Y').to_euler();return o
def lamp(n,pos,power,size):
 dt=bpy.data.lights.new(n,'AREA');dt.energy=power;dt.size=size
 return look(n,dt,pos,(0,0,.026))
ls=[lamp('D28 broad window',(-.32,-.50,.43),23,.48),
    lamp('D28 room bounce',(.30,-.32,.24),5,.35),lamp('D28 hard lateral',(.47,-.05,.17),25,.075)]
if a.sparse_overlay:raise SystemExit('D28 overlay deliberately HOLD; request separately after reviewed clean eye')
for view in a.view or ('front','minus63','plus72'):
 p0=positions[view]
 hard=abs(angles.get(view,0))>45;ls[0].hide_render=hard;ls[1].data.energy=1.25 if hard else 5;ls[2].hide_render=not hard
 if view.startswith('minus'):ls[2].location.x=-abs(ls[2].location.x);ls[2].rotation_euler=(Vector((0,0,.026))-ls[2].location).to_track_quat('-Z','Y').to_euler()
 else:ls[2].location.x=abs(ls[2].location.x);ls[2].rotation_euler=(Vector((0,0,.026))-ls[2].location).to_track_quat('-Z','Y').to_euler()
 world.node_tree.nodes.get('Background').inputs[1].default_value=.32 if hard else .50
 camera=bpy.data.cameras.new(view+'.macro')
 s.camera=look(camera.name,camera,p0,(0,-.014,.033))
 camera.lens=158
 R.resolution_x,R.resolution_y=344,184
 for mode,vis in [('native',opt_native),('matte',opt_matte)]:
  for o in opt_native+opt_matte:o.hide_render=o not in vis
  R.filepath=str(out/f'{view}__{mode}__bare.png')
  bpy.ops.render.render(scene=s.name,write_still=True)
print('RENDER_COMPLETE')
