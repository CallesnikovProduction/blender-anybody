"""Private D22-A1. Blender 4.3.2 --disable-autoexec -b <baseline> -P build_anatomy.py -- <out>.
Geometry is in metres. Only two objects receive reversible shapekeys; all others are retained.
"""
import bpy, math, sys, json, collections, hashlib
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from math import sin,cos,pi,exp
OUT=Path(sys.argv[-1]).resolve(); OUT.mkdir(parents=True,exist_ok=True)
assert hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest()=='8f57c14f8b203b8ddf5e585424d99c308d505f7049b0664c3939be6ee5e08253'
sc=bpy.context.scene
F,C,N=[bpy.data.objects[x] for x in ('ChippaFaceFit','GenericCraniumClosure','GenericNeckShoulderWitness')]
def pts(o):return [v.co.copy() for v in o.data.vertices]
def polys(o):return [tuple(p.vertices) for p in o.data.polygons]
f,c,n=map(pts,(F,C,N)); cp=polys(C);np=polys(N);fp=polys(F)
assert len(c)==469 and len(n)==672 and len(f)==1603
def smooth(a,b,x):
 t=max(0,min(1,(x-a)/(b-a)));return t*t*(3-2*t)
a=[v.copy() for v in c]
for i,v in enumerate(a):
 if i<36 or i==468: continue
 x,y,z=c[i];ring=i//36
 # Condition only underside of provisional closure, anchored at fitted facial ring and posterior pole.
 w=smooth(0,3.8,ring)*(1-smooth(8,12,ring))*(1-smooth(-.087,-.042,z))
 v.z+=.009*w*(.76+.24*exp(-(x/.038)**2))
def tree(v,p):return BVHTree.FromPolygons(v,p,all_triangles=True)
tc,ta=tree(c,cp),tree(a,cp)
def roof(tr,v):
 hit,_,_,_=tr.ray_cast((v.x,v.y,-.32),(0,0,1),.6)
 assert hit is not None, tuple(v)
 return hit.z
nn=[v.copy() for v in n]
for i,v in enumerate(nn):
 ring,idx=divmod(i,96)
 if ring>2:continue
 # Bring the top of the original witness inward; avoid transplanting a supposed photographed neck.
 s=[1,.52,.15][ring]
 v.x=.00021548+(v.x-.00021548)*(1-.115*s)
 v.y-=.012*s
 if ring==0:v.z=roof(ta,v)+.0045 # buried rim; not a welded join
 if ring==1:
  u=nn[idx];v.z += .14*(u.z-n[idx].z)
def apply(o,vec,key):
 assert o.data.shape_keys is None
 o.shape_key_add(name='Basis',from_mix=False)
 k=o.shape_key_add(name=key,from_mix=False)
 for p,v in zip(k.data,vec):p.co=v
 k.value=1; o['D22_A_role']='PROVISIONAL support, not an individualized photographed shape'
apply(C,a,'D22-A | submental plane');apply(N,nn,'D22-A | cervical seating')
def mm(v):return [round(float(x)*1000,4) for x in v]
def qstats(vals):
 s=sorted(vals);return {k:round(s[int(t*(len(s)-1))],5) for k,t in [('min',0),('median',.5),('p95',.95),('max',1)]}
def dt(v,w):return qstats([1000*(x-y).length for x,y in zip(v,w)])
def rimmeasure(v,tree):
 delta=[(roof(tree,p)-p.z)*1000 for p in v[:96]]
 return {'note':'vertical gap mm >0: neck top ends below closure. Negative: penetration.', 'open_samples':sum(d>.001 for d in delta),'of':len(delta),'signed_gap_mm':qstats(delta),'samples_mm':[round(s,3) for s in delta]}
met={'head_face_displacements_mm':dt(f,f),'closure_disp_mm':dt(c,a),'neck_disp_mm':dt(n,nn),'face_to_closure_max_old_and_new_mm':max(min((x-y).length for x in f) for y in c[:36])*1000,'seat_baseline':rimmeasure(n,tc),'seat_A':rimmeasure(nn,ta),'changed_vertices':{'closure':sum((x-y).length>1e-8 for x,y in zip(c,a)),'neck':sum((x-y).length>1e-8 for x,y in zip(n,nn))},'top_neck_z_range_mm_A':[min(v.z for v in nn[:96])*1000,max(v.z for v in nn[:96])*1000]}
# Drawing overlay. All visual lines/markers are real curve or small wire volume objects.
guides=bpy.data.collections.new('HEAD_GUIDES');sc.collection.children.link(guides)
guides['usage']='Optional construction guides. Render / viewport disabled by default. Translate no guides to fit the image.'
sub={}
for name in ['01 • axes and median plane','02 • envelope sections','03 • soft tissue and orbit','04 • provisional cranium and neck']:
 col=bpy.data.collections.new(name);guides.children.link(col);sub[name[:2]]=col
pal={'01':(.21,.52,.94,1),'02':(.08,.72,.72,1),'03':(.98,.44,.17,1),'04':(.65,.39,.86,1)}
mats={}
for k,color in pal.items():
 m=bpy.data.materials.new('D22 Guide '+k);m.diffuse_color=color;m.use_nodes=True;m.node_tree.nodes.clear();em=m.node_tree.nodes.new('ShaderNodeEmission');em.inputs['Color'].default_value=color;em.inputs['Strength'].default_value=.85
 out=m.node_tree.nodes.new('ShaderNodeOutputMaterial');m.node_tree.links.new(em.outputs[0],out.inputs['Surface']);mats[k]=m
def curve(name,segments,k,rad=.00055):
 d=bpy.data.curves.new('Guide | '+name,'CURVE');d.dimensions='3D';d.resolution_u=1;d.bevel_depth=rad;d.bevel_resolution=1
 for seg in segments:
  if len(seg)<2:continue
  s=d.splines.new('POLY');s.points.add(len(seg)-1)
  for p,co in zip(s.points,seg):p.co=(*co,1)
  if (Vector(seg[0])-Vector(seg[-1])).length<1e-7:s.use_cyclic_u=True
 o=bpy.data.objects.new('G | '+name,d);sub[k].objects.link(o);o.data.materials.append(mats[k]);o.color=pal[k];o.show_in_front=True;return o
def vec(x,y,z):return Vector((x,y,z))
for i,lab in enumerate('XYZ'):
 p=Vector((.0002,.028,0));q=p.copy();q[i]+=.089
 curve('axis +'+lab,[[p,q]],'01')
# A filled, selectable midsagittal datum is available in viewport in WIRE only. No opaque render plane.
x0=.0002;md=bpy.data.meshes.new('D22 median datum');md.from_pydata([(x0,-.077,-.095),(x0,.126,-.095),(x0,.126,.091),(x0,-.077,.091)],[],[(0,1,2,3)]); ob=bpy.data.objects.new('G | median plane X=0.2 mm (scene datum)',md);sub['01'].objects.link(ob);ob.display_type='WIRE';ob.hide_render=True;ob.color=pal['01']
def section(vs,ps,axis,offset):
 segs=[]
 for poly in ps:
  cross=[]
  for j,i in enumerate(poly):
   p,q=vs[i],vs[poly[(j+1)%len(poly)]];s=p[axis]-offset;t=q[axis]-offset
   if s*t<0:cross.append(p+(q-p)*(s/(s-t)))
  if len(cross)==2:segs.append(cross)
 return segs
for name,axis,val in [('forehead / transverse',2,.052),('malar / transverse',2,.001),('mandible / transverse',2,-.057),('cranial base / provisional',2,-.043),('vault / coronal provisional',1,.027),('occipital / provisional',1,.093),('mid-sagittal shell / provisional',0,x0)]:
 k='04' if 'provisional' in name else '02'
 curve(name,section(f,fp,axis,val)+section(a,cp,axis,val),k,.00059 if k=='02' else .00039)
ls={}
def marker(name,p,k,method,rad=.0016):
 p=Vector(p);ls[name]={'xyz_mm':mm(p),'origin':method,'category':k}
 v=[p+vec(rad,0,0),p+vec(0,rad,0),p+vec(-rad,0,0),p+vec(0,-rad,0)];t=p+vec(0,0,rad);b=p-vec(0,0,rad)
 o=curve(name,[[*v,v[0]],[t,v[0],b,v[2],t],[t,v[1],b,v[3],t]],k,.00042)
 for key,val in {'landmark':name,'basis':method}.items():o[key]=val
def fmark(name,idx):marker(name,f[idx],'03','FaceFit v%d; scene soft-tissue proxy'%idx)
for name,idx in {'sellion | nasal bridge':168,'nasal tip':4,'subnasale proxy':2,'alar wing R':98,'alar wing L':327,'mouth corner R':61,'mouth corner L':291,'lower lip':17,'upper lip':0,'pupil-line glabella proxy':8,'menton | chin':152,'inner canthus R':133,'inner canthus L':362,'outer canthus R':33,'outer canthus L':263,'forehead superior':10,'jaw angle proxy R':172,'jaw angle proxy L':397,'lateral malar proxy R':93,'lateral malar proxy L':323}.items():fmark(name,idx)
def ellipse(p,rx,ry,axes=(0,2),angle=0):
 pts=[]
 for j in range(65):
  t=2*pi*j/64;q=p.copy();q[axes[0]]+=rx*cos(t)*cos(angle)-ry*sin(t)*sin(angle);q[axes[1]]+=rx*cos(t)*sin(angle)+ry*sin(t)*cos(angle);pts.append(q)
 return pts
for side,ix in [('L',[263,362]),('R',[33,133])]:
 eye=pts(bpy.data.objects['Eye aperture and iris • approximate '+side]);center=eye[0]
 marker('visible iris center '+side+' | insert proxy',center,'03','original insert center v0; not globe centre')
 gc=center+vec(0,.0116,0)
 marker('globe center '+side+' | PROVISIONAL',gc,'04','constructed 11.6mm posterior to insert: display only, unverifiable')
 outline=curve('orbit envelope '+side+' | PROVISIONAL',[ellipse(gc,.019,.012)],'04',.00045);outline['basis']='guide envelope only; not a CT orbital rim'
for name,p in [('occiput PROVISIONAL',max(a,key=lambda v:v.y)),('vault apex PROVISIONAL',max(a,key=lambda v:v.z)),('base centre PROVISIONAL',vec(.0002,.043,-.043)),('ear attachment R PROVISIONAL',vec(-.077,.042,.004)),('ear attachment L PROVISIONAL',vec(.077,.042,.004)),('neck inlet centre PROVISIONAL',sum(nn[:96],Vector())/96)]:
 marker(name,p,'04','generic construction datum, obscured or unavailable; not individualized',.0021)
curve('neck inlet | buried rim PROVISIONAL',[[*nn[:96],nn[0]]],'04')
def dims(v):return [round((max(p[i] for p in v)-min(p[i] for p in v))*1000,4) for i in range(3)]
met['dimensions_xyz_mm']={'face_before_and_after':dims(f),'head_face_plus_closure_before':dims(f+c),'head_face_plus_closure_A':dims(f+a),'neck_before':dims(n),'neck_A':dims(nn)}
met['landmarks']=ls
met['scene_proxy_measurements_mm']={}
for label,i,j,axis in [('bi-malar lateral proxy | X',93,323,0),('bi-gonial proxy | X',172,397,0),('forehead edge to bridge | Z',10,168,2),('bridge to nose-base proxy | Z',168,2,2),('nose-base proxy to chin | Z',2,152,2),('nose protrusion vs bridge | Y',168,4,1),('upper lip vs bridge | Y',168,0,1),('chin vs bridge | Y',168,152,1),('inner canthal width | X',133,362,0)]:
 met['scene_proxy_measurements_mm'][label]={'v':[i,j],'signed_B_minus_A':round((f[j][axis]-f[i][axis])*1e3,4),'unchanged':True}
guides.hide_render=True;guides.hide_viewport=True
# Neutral shutter for stored source view is left to integration; keep native views untouched.
met['notes']=['A closes the visible free upper rim by controlled overlap, not welding. A is not a continuous head-neck asset.','No authenticated photo scale, focal calibration, lateral ear or full side view. Shapes behind facial rim are construction alternatives.','No camera change. Facial shell, eye inserts, groom and cosmetics never edited. No UV layers exist on these three source meshes.']
(OUT/'anatomy_metrics.json').write_text(json.dumps(met,ensure_ascii=False,indent=2))
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'anatomy.blend'),compress=True)
