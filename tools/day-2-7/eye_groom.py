"""D27 eye/groom diagnostic. Never save a scene or export live geometry/reference coordinates."""
import argparse, hashlib, json, math, sys
from pathlib import Path
from collections import Counter
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,required=True)
p.add_argument('--scene',default='12 | Crown • Whole-head integration')
p.add_argument('--face',default='D26 | FaceFit and folded lid margins')
p.add_argument('--support',default='D26 | Cranial vault and cervical support')
p.add_argument('--prefix',default='D26 | ')
p.add_argument('--eye',action='append',default=[],help='Override role.side=exact object name')
p.add_argument('--target-camera',help='Read exact camera position into extra ray probe')
p.add_argument('--legacy-file',type=Path)
p.add_argument('--render',action='store_true')
p.add_argument('--sparse-overlay',action='store_true',help='requires explicit underlying-eye pass by caller')
p.add_argument('--approved-source-sha',help='Required only for the opt-in render, after reviewed clean-eye pass')
a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
out=a.out.resolve()
if out.parent!=Path(__file__).resolve().parent:raise ValueError('write only into the QA dir')
out.mkdir(exist_ok=True,mode=0o700)
source=bpy.data.scenes[a.scene]
bpy.context.window.scene=source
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
for n,o in layers.items():
 stride,ring,label=face_objects[n]
 V,F=mesh(o);groom=tree((V,F));cmp=V.reshape((-1,stride//ring,ring,3)).mean(axis=2) if stride else None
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
# Use fixed optical-only cameras and each baffle's projected envelope instead of marking personal coordinates.
positions={'front':(0,-.52,.038),'right_oblique':(.33,-.47,.055),'hard_right':(.51,-.288,.063),'hard_left':(-.51,-.288,.063)}
if a.target_camera:positions['target_pose']=tuple(named(a.target_camera).matrix_world.translation)
density=39
for view,xyz in positions.items():
 vcam=Vector(xyz);r={}
 for ss in 'LR':
  data=E[ss]['pupil'][0];ctr=Vector(np.mean(data,axis=0));axis=(ctr-vcam).normalized();e1=axis.cross(Vector((0,0,1))).normalized();e2=e1.cross(axis).normalized()
  ys=[]
  for pt in data:
   d=Vector(pt)-vcam
   t=axis.dot(ctr-vcam)/axis.dot(d)
   q=vcam+t*d-ctr;ys.append((q.dot(e1),q.dot(e2)))
  q=np.array(ys);base=q.min(axis=0);top=q.max(axis=0);state=Counter();gate=Counter();n_off=0
  for X in np.linspace(base[0],top[0],density):
   for Y in np.linspace(base[1],top[1],density):
    direction=(ctr+float(X)*e1+float(Y)*e2-vcam).normalized()
    alone=T[ss]['pupil'].ray_cast(vcam,direction,2)
    if alone[0] is None:continue
    d,k=most_front({'skin':skin,**{name:obj for name,obj in T[ss].items() if name!='cornea'}},vcam,direction,2)
    state[k]+=1
    iris=T[ss]['iris'].ray_cast(vcam,direction,2)
    central=np.linalg.norm((np.array((X,Y))-(base+top)*.5)/((top-base)*.5))<=.70
    if central and (iris[0] is None or iris[3]>alone[3]):gate[k]+=1
    if T[ss]['cornea'].ray_cast(vcam,direction,2)[0] is not None:n_off+=1
  r[ss]={'valid_baffle_target_rays':sum(state.values()),'first_opaque_owner_no_refraction':dict(state),'rays_cross_clear_cornea':n_off,
         'visible_baffle_ratio_no_refraction':state['pupil']/sum(state.values()) if state else None,
         'central_bore_iris_cleared_q':dict(gate), 'central_bore_visible_ratio':gate['pupil']/sum(gate.values()) if gate else None}
 report['pupil_geometry'][view]=r
report['notes']=['Local normal is diagnostic, not global inside. Baffle ray is an opaque geometry probe and omits refraction and material effects. Hard side may naturally occlude far eye. No photographic claim. No scalp or liner in any render.']
(out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print('CONTACT_PREP_COMPLETE',flush=True)
if not a.render:sys.exit(0)
s=bpy.data.scenes.new('D27 eye diagnostic / unsaved')
R=s.render;R.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=36;s.cycles.seed=14;s.cycles.max_bounces=12;s.cycles.transmission_bounces=12;s.cycles.transparent_max_bounces=8;s.cycles.use_denoising=False
R.threads_mode='FIXED';R.threads=2;R.resolution_percentage=100;R.image_settings.file_format='PNG'
R.use_compositing=False;s.view_settings.view_transform='AgX';s.view_settings.exposure=0
world=bpy.data.worlds.new('D27 ambient / unsaved');world.use_nodes=True
world.node_tree.nodes.get('Background').inputs[0].default_value=(.32,.36,.43,1);s.world=world
def link_copy(o):
 cp=o.copy();cp.hide_render=False;s.collection.objects.link(cp);return cp
for o in (face,support,*[o for d in eyes.values() for o in d.values()]):link_copy(o)
def look(n,data,pos,target):
 o=bpy.data.objects.new(n,data);s.collection.objects.link(o);o.location=pos;o.rotation_euler=(Vector(target)-Vector(pos)).to_track_quat('-Z','Y').to_euler();return o
def lamp(n,pos,power,size):
 dt=bpy.data.lights.new(n,'AREA');dt.energy=power;dt.size=size
 return look(n,dt,pos,(0,0,.026))
ls=[lamp('D27 broad window',(-.32,-.50,.43),27,.48),
    lamp('D27 room bounce',(.30,-.32,.24),5,.35),lamp('D27 hard lateral',(.47,-.05,.17),25,.075)]
overlay=[]
if a.sparse_overlay:
 if a.approved_source_sha!=report['source_sha256']:raise ValueError('approved source hash required for sparse test')
 enabled=[v for v in report['contact'].values() if v['kind'] in ('natural-brow','lash-D')]
 if any(v['in_front_by_002mm'] or any(k!='skin' for k in v['first_hit_owners']) or any(q['pairs'] for q in v.get('triangle_overlap',{}).values()) for v in enabled):
  raise ValueError('failed local contact: optional layers remain HOLD')
 oc=bpy.data.collections.new('D27 sparse legacy proof • OPT-IN only');s.collection.children.link(oc)
 mat=bpy.data.materials.new('D27 neutral hair proof');mat.use_nodes=True
 nd=mat.node_tree.nodes.get('Principled BSDF');nd.inputs['Base Color'].default_value=(.073,.054,.048,1);nd.inputs['Roughness'].default_value=.67
 for n,o in layers.items():
  stride,ring,kind=face_objects[n]
  if kind not in ('natural-brow','lash-D'):continue
  vv,ff=mesh(o);center=vv.reshape((-1,stride//ring,ring,3)).mean(axis=2)[:,0,:]
  groups=[np.flatnonzero(center[:,0]<0),np.flatnonzero(center[:,0]>=0)] if kind=='natural-brow' else [np.arange(len(center))]
  keep=[]
  for ix in groups:
   ix=ix[np.argsort(center[ix,0])]
   wanted=24 if kind=='natural-brow' else (13 if '_upper_' in n else 5)
   keep+=list(ix[np.unique(np.rint(np.linspace(1,len(ix)-2,wanted)).astype(int))])
  old_indices=[q for i in keep for q in range(i*stride,(i+1)*stride)];mapping={old:new for new,old in enumerate(old_indices)}
  ff1=[[mapping[int(z)] for z in f] for f in ff if int(f[0]) in mapping]
  m=bpy.data.meshes.new('D27 '+n);m.from_pydata(vv[old_indices].tolist(),[],ff1);m.materials.append(mat)
  ob=bpy.data.objects.new('D27 sparse '+n,m);oc.objects.link(ob);overlay.append(ob)
for view in ('front','hard_right'):
 p0=positions[view]
 hard=view.startswith('hard');ls[0].hide_render=hard;ls[1].data.energy=1.25 if hard else 5;ls[2].hide_render=not hard
 world.node_tree.nodes.get('Background').inputs[1].default_value=.32 if hard else .55
 for shot in ('whole','crop'):
  camera=bpy.data.cameras.new(f'{view}.{shot}')
  s.camera=look(camera.name,camera,p0,(0,.020,-.055) if shot=='whole' else (0,-.014,.033))
  camera.lens=49 if shot=='whole' else 155
  R.resolution_x,R.resolution_y=(288,344) if shot=='whole' else (344,182)
  for mode in (('off','sparse') if overlay else ('off',)):
   for o in overlay:o.hide_render=mode=='off'
   R.filepath=str(out/f'{view}__{shot}__{mode}.png')
   bpy.ops.render.render(scene=s.name,write_still=True)
print('RENDER_COMPLETE')
