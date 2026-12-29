"""Private/synthetic builder for F against the exact released E. Blender 4.3.2.
bpy and NumPy only. Read no photograph, and do not write to the source file.
blender -b --disable-autoexec character-geometry.blend -P build_F.py -- output-directory
Units internally mm, Blender coordinates metres.
"""
from pathlib import Path
import bpy,sys,math,json,collections,numpy as np,hashlib
from mathutils import Vector
from mathutils.bvhtree import BVHTree
args=sys.argv[sys.argv.index('--')+1:]
DEST=Path(args[0]); DEST.mkdir(exist_ok=True)
variant=args[1] if len(args)>1 else 'F1';assert variant in ('F1','F2')
source=Path(bpy.data.filepath);sha=hashlib.sha256(source.read_bytes()).hexdigest()
assert sha=='aef7256be26131a6bde210f405dfb80b62c49d41f7d491614df028aba7f78c69'
B=next(x for x in bpy.data.scenes if x.name.startswith('01 |'));E=next(x for x in bpy.data.scenes if x.name.startswith('08 |'))
F=E.copy();F.name='10 | F • Volumetric ocular anatomy';F.use_fake_user=True
FE=E.objects['E24 | FaceFit and folded lid margins']
for c in list(F.collection.children):
 if FE.name in c.all_objects or 'SECTIONS' in c.name:F.collection.children.unlink(c)
work=bpy.data.collections.new('F25 | ocular anatomy');F.collection.children.link(work)
proof=bpy.data.collections.new('F25 | construction guides'); F.collection.children.link(proof);proof.hide_render=True
FF=FE.copy();FF.data=FE.data.copy();FF.name='F25 | FaceFit and folded lid margins';work.objects.link(FF)
FF['F25 technical contact']='Original E margins, operating key and groups retained without cosmetic changes.'
def points(o,scene):
 bpy.context.window.scene=scene;bpy.context.view_layer.update()
 obj=o.evaluated_get(bpy.context.evaluated_depsgraph_get());d=obj.data
 return np.array([list((obj.matrix_world@v.co)*1000.) for v in d.vertices]),[tuple(p.vertices) for p in d.polygons]
ev,et=points(FE,E);ftr=BVHTree.FromPolygons(ev/1000.,et,all_triangles=True)
def hit(tr,xz):
 x,z=map(float,xz);h,n,i,d=tr.ray_cast((x/1000,-.120,z/1000),(0,1,0),.170)
 return None if h is None else float(h.y*1000)
def group(o,name):
 v=o.vertex_groups[name];return [q.index for q in o.data.vertices if any(g.group==v.index for g in q.groups)]
def smooth(x):
 x=min(1.,max(0.,x));return x*x*(3.-2.*x)
def smx(a,b,s=.16):
 # C1 upper bound instead of a hard min/max kink near the buried collar.
 h=max(s-abs(a-b),0.)/s;return max(a,b)+h*h*s*.25
def pigment(eye):
 v,t=points(eye,B);m=eye.data.color_attributes['Color'];colors=np.array([list(c.color) for c in m.data]);bright=colors[:,:3].mean(axis=1)
 tri=np.array(t);e=np.unique(np.sort(np.concatenate([tri[:,u] for u in [(0,1),(1,2),(2,0)]],axis=0),axis=1),axis=0)
 def fit(thresh):
  seg=e[(bright[e[:,0]]<=thresh)!=(bright[e[:,1]]<=thresh)];a,b=v[seg[:,0]],v[seg[:,1]];u,w=bright[seg[:,0]],bright[seg[:,1]]
  g=(a+(b-a)*((thresh-u)/(w-u))[:,None])[:,[0,2]]
  for n in range(4):
   aa=np.column_stack((2*g,np.ones(len(g))));bb=(g*g).sum(axis=1);c=np.linalg.lstsq(aa,bb,rcond=1e-8)[0];rr=np.linalg.norm(g-c[:2],axis=1)
   med=np.median(rr);qq=np.abs(rr-med)<.16
   if np.count_nonzero(qq)>20:g=g[qq]
  return dict(centre_xz_mm=list(c[:2]),radius_model_mm=float(med),n=len(g),sigma=float(np.std(rr)))
 return {'nominal':fit(.014), 'sensitivity':{str(k):fit(k) for k in [.011,.017,.021]}, 'legacy_geometric_apex_mm':v[0].tolist()}
def mat(name,rgb,rough,ior=1.45,trans=0.):
 m=bpy.data.materials.new(name);m.use_nodes=True;m.diffuse_color=(*rgb,1)
 p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*rgb,1);p.inputs['Roughness'].default_value=rough;p.inputs['IOR'].default_value=ior;p.inputs['Transmission Weight'].default_value=trans
 return m
materials={'sclera':mat('F25 | Sclera',(.52,.49,.45),.34),'cornea':mat('F25 | Cornea',(1,1,1),.048,1.376,1.),
           'iris':mat('F25 | Iris',(.072,.066,.059),.58),'pupil':mat('F25 | Pupil baffle',(.009,.009,.009),.74)}
n=128;ang=np.arange(n)*math.tau/n;dirs=np.column_stack((np.cos(ang),np.sin(ang)))
parts={}
def join(par,a,b):
 if len(a)==1:
  par.extend((a[0],b[(j+1)%n],b[j]) for j in range(n));return
 if len(b)==1:
  par.extend((a[j],a[(j+1)%n],b[0]) for j in range(n));return
 par.extend(z for j in range(n) for z in [(a[j],a[(j+1)%n],b[(j+1)%n]),(a[j],b[(j+1)%n],b[j])])
def assemble(name,mm_rings,cyclic,part,uv0):
 vs=[];fs=[];ls=[]
 for i,ring in enumerate(mm_rings):
  ids=list(range(len(vs),len(vs)+len(ring)));vs.extend(np.asarray(ring).tolist());ls.append(ids)
 for j in range(1,len(ls)):join(fs,ls[j-1],ls[j])
 if cyclic:join(fs,ls[-1],ls[0])
 sf=np.asarray(vs)/1000.;tf=np.asarray(fs)
 vol=np.sum(np.einsum('ij,ij->i',sf[tf[:,0]],np.cross(sf[tf[:,1]],sf[tf[:,2]])))/6
 if vol<0:fs=[tuple(reversed(p)) for p in fs];vol=-vol
 assert vol>1e-12
 dat=bpy.data.meshes.new(name+' • mesh');dat.from_pydata(sf,[],fs);dat.update();ob=bpy.data.objects.new(name,dat);work.objects.link(ob)
 ob.data.materials.append(materials[part]);
 for f in dat.polygons:f.use_smooth=True
 uv=dat.uv_layers.new(name='EYE_OPTIC_XZ')
 for lp in dat.loops:
  v=vs[lp.vertex_index]; uv.data[lp.index].uv=(.5+(v[0]-uv0[0])/32.,.5+(v[2]-uv0[1])/32.)
 ob['F25 nominal volume mm3']=float(vol)*1e9
 ob['geometry role']=part
 return ob,{'v':vs,'p':fs,'volume_mm3':float(vol)*1e9,'rings':ls}
def dm(xz,y):return np.stack((xz[:,0],np.broadcast_to(y,(len(xz),)),xz[:,1]),axis=1)
def dsec(c,u,v,t):
 a=u-c; w=v-u; nm=t[0]*w[:,1]-t[1]*w[:,0]; nm=np.where(abs(nm)<1e-12,1e-12,nm)
 ray=(a[:,0]*w[:,1]-a[:,1]*w[:,0])/nm; s=(a[:,0]*t[1]-a[:,1]*t[0])/nm
 valid=(ray>0)&(s>=-1e-8)&(s<=1.+1e-8)
 assert valid.any(),(c.tolist(),t.tolist())
 return float(min(ray[valid]))
for side in 'RL':
 q=pigment(B.objects['Eye aperture and iris • approximate '+side]); gaze=np.array(q['nominal']['centre_xz_mm'])
 geometric=np.array(q['legacy_geometric_apex_mm']);gp=geometric[[0,2]]
 eo=E.objects['E24 | Optical shell '+side];vv,ff=points(eo,E);gtr=BVHTree.FromPolygons(vv/1000.,ff,all_triangles=True)
 rim=ev[group(FE,'E24 '+side+' | rim')][:,[0,2]]; rr1=np.roll(rim,-1,axis=0)
 rlim=6.10;rp=float(q['nominal']['radius_model_mm']);ri=6.48
 # Angular parameter about inherited pigment axis, not the geometric pole. Use genuine prior aperture exit at each direction.
 exits=np.array([dsec(gaze,rim,rr1,a) for a in dirs])
 ce=hit(gtr,gaze); assert ce is not None
 def xy(r):return gaze+dirs*np.broadcast_to(r,(n,))[:,None]
 def ocular_y(i,r):
  section=exits[i];a=dirs[i];xz=gaze+a*r
  e=hit(gtr,xz)
  if e is not None and r<section-.115:return e
  if e is not None and r<=section+.095:return e
  # Exact seat remains through the visible rim; beyond the proven eye aperture extend in depth behind opaque skin,
  # not by a generic sphere. Guard also handles the two sharply tapered canthi.
  d=max(0., r-section);safe_r=max(0.,section-.035)
  y1=hit(gtr,gaze+a*safe_r);y0=hit(gtr,gaze+a*max(0.,safe_r-.40))
  if y1 is None or y0 is None:y1=ce+.032*section*section; y0=y1-.08
  slope=min(.9,max(-.35,(y1-y0)/.4));f=hit(ftr,xz)
  proto=y1+slope*(d+.035)+.082*d*d
  if f is not None:
   lift=smooth((d-.08)/.22)
   proto=(1-lift)*proto+lift*smx(proto,f+.36)
  if e is not None: return (1-smooth((d-.092)/.22))*e+smooth((d-.092)/.22)*proto
  return proto
 def dep(r,optic=True):
  rad=np.broadcast_to(r,(n,));
  y=np.array([ocular_y(i,float(s)) for i,s in enumerate(rad)])
  if optic:
   for i,x in enumerate(rad):
    # Small corneal apex, broad smooth decay. Hold load-bearing E rim almost exactly even where the glass surface crosses under a lid.
    s=min(1.,x/rlim); t=exits[i]-x
    rimprotect=.04+.96*smooth((t-.05)/.82)
    y[i]-=.40*(1-s*s)**2*rimprotect
  return y
 def surf(r,which):
  x=xy(r);y=dep(r)
  if variant=='F2' and which=='sclera_contact' and side=='R':
   rad=np.broadcast_to(r,(n,))
   for i in range(n):
    phase=abs((ang[i]+.13+math.pi)%math.tau-math.pi)
    da=rad[i]-exits[i]
    wt=smooth((.145-phase)/.10)*smooth((da+.80)/.33)*smooth((1.17-da)/.31)
    if wt>0.:
     e0=hit(gtr,x[i])
     if e0 is not None:
      lift=min(.235,max(.0,y[i]-e0)+.17)
      y[i]-=wt*lift
  if which=='back':
   s=np.asarray(r)/rlim;y=y+(.53+.15*s*s)
  return dm(x,y)
 cp0=dsec(gaze,rim,rr1,np.array([1.,0.]))
 outward_good=8.8  # part-to-part divider is independent of bridge; geometric support behind all x/z.
 # Ellipsoid across side and back, centred on old cap geometric centre, not on painted gaze.
 axr,azr=16.95,12.25
 off=gaze-gp
 rim_outer=[]
 for a in dirs:
  A=(a[0]/axr)**2+(a[1]/azr)**2;bb=2*(a[0]*off[0]/axr**2+a[1]*off[1]/azr**2);c=(off[0]/axr)**2+(off[1]/azr)**2-1
  rim_outer.append((-bb+math.sqrt(bb*bb-4*A*c))/(2*A))
 outer=np.array(rim_outer)
 assert np.min(outer-rlim)>3.
 # Real corneal membrane closed around a small noncoplanar buried mating lip. Interface dimensions recorded.
 fcor=[np.array([[gaze[0],ce-.40,gaze[1]]])]
 fcor+=[surf(r,'front') for r in np.linspace(.22,rlim,27)]
 fcor+=[dm(xy(rlim-.038),dep(rlim)+.34)]
 fcor+=[surf(r,'back') for r in np.linspace(rlim-.065,.22,27)]
 fcor+=[np.array([[gaze[0],ce-.40+.53,gaze[1]]])]
 cor,cv=assemble('F25 | Corneal shell '+side,fcor,False,'cornea',gp)
 cor['construction']='Closed transparent membrane. Displaced lens front and distinct posterior faces; internal aqueous modeled as air equivalent.'
 cor['optical axis']=side;cor['corneal front nominal apex Y mm']=ce-.40;cor['thickness target Y mm']=(.53,.68)
 # Watertight *tissue wall* (not globe-filled white volume intersecting a lens). Two open bowl poles with a continuous limbal lip.
 shell=[]
 for k in range(30):
  t=k/29.;r=rlim+(outer-rlim)*(t**1.16); shell.append(surf(r,'sclera_contact'))
 end=xy(outer);endY=shell[-1][:,1]
 for k in [0.12,.25,.38,.50,.61,.72,.81,.89,.95,.98]:
  r=math.cos(k*math.pi/2); x=gp+(end-gp)*r;yy=endY*(1-k)+(-15.3)*k
  # Start in posterior direction without an interpenetrating front dome.
  fval=[hit(ftr,a) for a in x];yy=np.array([max(y,s+.6) if s is not None else y for y,s in zip(yy,fval)])
  shell.append(dm(x,yy))
 shell.append(np.array([[gp[0],-15.30,gp[1]]]))
 # Outer and inner wall have separate posterior poles but belong to the same watertight cavity wall.
 inward=[]
 for k in [0.12,.25,.38,.50,.61,.72,.81,.89,.95,.98]:
  r=math.cos(k*math.pi/2);x=gp+(end-gp)*r*.94;yy=(endY-.80)*(1-k)+(-16.55)*k
  fval=[hit(ftr,a) for a in x];yy=np.array([max(y,s+.45) if s is not None else y for y,s in zip(yy,fval)])
  inward.append(dm(x,yy))
 # The inner posterior surface is deeper than iris once it is in the iris's radially open cavity.
 # Order inner rings from limbus to posterior; assembly below closes by joining reversed inner rings to reversed outer edge through a lip.
 # Assemble a single mesh with a disconnected outer/inner strip only until the limbal join is appended.
 last_outer=len(shell)-1; sub_r=[]
 for k in range(19):
  t=k/18.;r=(rlim-.102)+(outer*.94-(rlim-.102))*(t**1.16)
  depth=dep(r)+(.77+.35*math.sin(math.pi*t));sub_r.append(dm(xy(r),depth))
 # The two strips share the same eye-hole perimeter by a narrow sloped connecting wall, avoiding coincident lens faces.
 inner=sub_r+inward+[np.array([[gp[0],-16.55,gp[1]]])]
 def close_sclera(shell,inner):
  # Construct from inner posterior pole -> inner wall -> lower lip -> outer surface -> outer posterior pole, with no collapsed ring.
  outer_lip=dm(xy(rlim-.024),dep(rlim)+.18)
  return list(reversed(inner))+[outer_lip]+shell
 sc,sv=assemble('F25 | Scleral volume '+side,close_sclera(shell,inner),False,'sclera',gp)
 sc['construction']='Watertight peripheral tissue wall carrying an inner cavity. Posterior and hidden ellipsoid are engineering scaffold only.'
 sc['axis datum']='Original E geometry pole; separate from painted iris axis.'
 # Iris ring is independently editable with an actual pupil bore. Seat conservatively behind the internal corneal surface.
 innerdepth=(np.max(surf(rp,'back')[:,1])+.34)
 iris_plane=max(ce+1.86,innerdepth)
 def iriseval(r):
  local=iris_plane+.11*((r-rp)/(ri-rp))**2
  need=dep(min(r,rlim))+.68+.32
  y=np.array([smx(float(local),float(val),.11) for val in need])
  return y
 iris_top=[dm(xy(r),iriseval(r)) for r in np.linspace(rp,ri,16)]
 iris_bot=[dm(xy(r),iriseval(r)+.24) for r in np.linspace(ri,rp,16)]
 ir,iv=assemble('F25 | Iris diaphragm '+side,iris_top+iris_bot,True,'iris',gp)
 ir['construction']='A volumetric diaphragm with a real central pupil bore. UV not a repositioning instruction.'
 ir['legacy iris pigment reference note']='Centroid derived from actual original pupil boundary bands, not the geometric E24 cap apex.'
 # A central baffle behind iris visible only down the bore, with substantial radius margin for oblique rays.
 tipY=max(np.max(iriseval(rp))+.59,iris_plane+.67);bafR=4.34
 pstart=[[gaze[0],tipY+.23,gaze[1]]]
 if variant=='F2':
  # Technical correction: pupil remains real bore plus a recessed object; its overhanging circumference
  # must not jump in front of the iris where the iris bows deeper. Preserve apex depth and iris/cornea.
  rays=sorted(set(np.linspace(.35,bafR,20).tolist()+[rp-.30,rp-.12,rp,rp+.23,rp+.48]))
  def backer_y(radius):
   yc=tipY+.23-.23*(radius/bafR)**2
   seat=iriseval(max(rp,radius))+.72 # iris front +.24 thickness +.48 margin
   w=smooth((radius-(rp-.30))/.30)
   return yc+w*np.maximum(seat-yc,0.)
  bfront=[dm(xy(r),backer_y(r)) for r in rays]
  bback=[dm(xy(r),backer_y(r)+(.79+.07*(r/bafR)**2)) for r in reversed(rays)]
 else:
  bfront=[dm(xy(r),tipY+.23-.23*(r/bafR)**2) for r in np.linspace(.35,bafR,12)]
  bback=[dm(xy(r),tipY+1.02-.16*(r/bafR)**2) for r in np.linspace(bafR,.35,12)]
 pend=[[gaze[0],tipY+1.02,gaze[1]]]
 pu,pv=assemble('F25 | Pupil baffle '+side,[pstart]+bfront+bback+[pend],False,'pupil',gp)
 pu['construction']='Opaque recessed under-pupil light baffle, NOT a painted front pupil.'
 a=bpy.data.objects.new('F25 | Optical axis '+side,None);proof.objects.link(a);a.empty_display_type='ARROWS';a.empty_display_size=.006
 a.location=(gaze[0]/1000,(ce-.40)/1000,gaze[1]/1000)
 a['forward direction world']=(0.,-1.,0.);a['provenance']='Legacy painted pupil centroid in XZ; depth optical prototype; old front pole is separate.'
 for nme,rings,role in [('apex and limbus',fcor,'cornea')]:
  c=bpy.data.curves.new('F25 | '+side+' '+nme,'CURVE');c.dimensions='3D';c.resolution_u=1;c.bevel_depth=.00019
  ln=c.splines.new('POLY');ln.points.add(1);ln.points[0].co=(gaze[0]/1000,(ce-.40-.010)/1000,gaze[1]/1000,1);ln.points[1].co=(gaze[0]/1000,(ce-.40-8)/1000,gaze[1]/1000,1)
  o=bpy.data.objects.new('F25 | '+side+' painted gaze axis',c);proof.objects.link(o);o.hide_render=True
 parts[side]={'painted':q,'preserved_aperture_rays':exits.tolist(),'axis_world_xyz_mm':[gaze[0],ce-.40,gaze[1]],'iris_bore_radius_mm':rp,'cornea_limit_mm':rlim,'iris_outer_radius_mm':ri,
 'nominal_vitreous_air_equivalent':True,'posterior_sclera_nominal_y_mm':[-15.30,-16.55],
 'objects':{'cornea':cv,'sclera':sv,'iris':iv,'pupil':pv}}
# Working scenes never re-save E; no operator material integration.
bpy.context.window.scene=B
bpy.context.preferences.filepaths.save_version=0
(DEST/'F-geometry-index.json').write_text(json.dumps({'variant':variant,'base_sha':sha,'candidate_scene':F.name,'optical_parts':parts},separators=(',',':'),default=lambda q:q.item()))
bpy.ops.wm.save_as_mainfile(filepath=str((DEST/'anatomy_F.blend').resolve()),compress=True)
