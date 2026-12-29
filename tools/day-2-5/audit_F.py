"""Reopen F and independently sample full topology, internal optical path, and same-view visible aperture.
blender -b --disable-autoexec anatomy_F.blend -t 2 -P audit_F.py -- output-dir
"""
import bpy,json,sys,math,collections,numpy as np,hashlib
from pathlib import Path
from mathutils.bvhtree import BVHTree
from mathutils import Vector
out=Path(sys.argv[-1]);X=json.loads((out/'F-geometry-index.json').read_text())
B=next(x for x in bpy.data.scenes if x.name.startswith('01 |'));E=next(x for x in bpy.data.scenes if x.name.startswith('08 |'));F=next(x for x in bpy.data.scenes if x.name.startswith('10 |'))
assert bpy.context.window.scene==B and len(bpy.data.scenes)==10
def capture(o,S):
 bpy.context.window.scene=S;bpy.context.view_layer.update();b=o.evaluated_get(bpy.context.evaluated_depsgraph_get())
 return np.array([list((b.matrix_world@x.co)*1000.) for x in b.data.vertices]),[tuple(p.vertices) for p in b.data.polygons]
def view(s,n):
 obj=s.objects[n];v,t=capture(obj,s);return v,t,BVHTree.FromPolygons(v/1000.,t,all_triangles=True)
fb=view(E,'E24 | FaceFit and folded lid margins');ff=view(F,'F25 | FaceFit and folded lid margins')
mE=E.objects['E24 | FaceFit and folded lid margins'];mF=F.objects['F25 | FaceFit and folded lid margins']
def group(o,s):
 g=o.vertex_groups[s];return [q.index for q in o.data.vertices if any(z.group==g.index for z in q.groups)]
assert fb[1]==ff[1]
def rv(tr,p,d=(0,1,0)):
 h,n,i,dep=tr.ray_cast(p,d,.30);return (None if h is None else float(dep)*1000.)
def cast(tr,p,d=(0,1,0)):
 h,n,i,dep=tr.ray_cast(p,d,.30);return (np.array(h)*1000 if h is not None else None)
def allhits(tr,p,d=(0,1,0),cap=12):
 p=np.array(p);d=np.array(d);v=[]
 for k in range(cap):
  h,n,i,dep=tr.ray_cast(p,d,.30)
  if h is None:break
  q=np.array(h);v.append(np.dot(q,d)*1000.)
  p=q+d*.000002
 return v
def pair_contacts(A,B,skip_if_empty=False):
 aa,at,ac=A;bb,bt,bc=B
 pairs=ac.overlap(bc)
 def inside(a,b):
  joints=[]
  for t,p in [(a,b),(b,a)]:
   e1=p[1]-p[0];e2=p[2]-p[0]
   for i in range(3):
    q=t[i];d=t[i-1]-q;h=np.cross(d,e2);det=e1@h
    if abs(det)<1e-10:continue
    s=q-p[0];u=(s@h)/det
    if not -1e-6<=u<=1+1e-6:continue
    w=np.cross(s,e1);v=(d@w)/det
    if v<-1e-6 or v+u>1+1e-6:continue
    r=(e2@w)/det
    if -1e-6<=r<=1.+1e-6:joints.append(q+r*d)
  return joints
 points=[];unresolved=0
 for i,j in pairs:
  x=inside(aa[list(at[i])],bb[list(bt[j])])
  if len(x):points.extend(x)
  else:unresolved+=1
 return np.array(points).reshape((-1,3)),unresolved
def meshqa(A):
 v,t,tr=A; e=collections.defaultdict(list);ai=np.array(t);x=v[ai];p=[set(i) for i in t]
 for f in t:
  for a,b in zip(f,f[1:]+f[:1]):e[tuple(sorted((a,b)))].append(a<b)
 v0=np.dot(x[:,0],np.zeros(3)) if False else float(np.einsum('ij,ij->i',x[:,0],np.cross(x[:,1],x[:,2])).sum()/6.)
 self0=[(i,j) for i,j in tr.overlap(tr) if i<j and not(p[i]&p[j])]
 return {'vertices':len(v),'faces':len(t),'boundary_edges':sum(len(z)==1 for z in e.values()),'twisted_or_overloaded_edges':sum(len(z)>2 or (len(z)==2 and z[0]==z[1]) for z in e.values()),
  'signed_volume_mm3':v0, 'nonincident_self_intersections':len(self0),'self_pairs_example':self0[:5], 'min_triangle_area_mm2':float(np.linalg.norm(np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]),axis=1).min()/2)}
def near_dist(p,poly):
 a=poly;e=np.roll(a,-1,axis=0)-a;delta=p[:,None,:]-a;t=np.clip(np.sum(delta*e,axis=2)/np.sum(e*e,axis=1),0,1)
 return np.min(np.linalg.norm(delta-t[:,:,None]*e,axis=2),axis=1)
def section(v,t,ax,val):
 vr=v[np.asarray(t)];d=vr[:,:,ax]-val; mask=(d.min(axis=1)<=0)&(d.max(axis=1)>=0);lines=[]
 for q,s in zip(vr[mask],d[mask]):
  cr=[]
  for i in range(3):
   j=i-1
   if abs(s[i])<1e-7:cr.append(q[i])
   if s[i]*s[j]<0:cr.append(q[i]+s[i]/(s[i]-s[j])*(q[j]-q[i]))
  if len(cr)==2:lines.append([x.tolist() for x in cr])
 return lines
def vis(rim,axis,ad,el,B,F):
 # sample shared orthographic window; exposure is obstruction by actual face, with corneal front counted in F.
 az,el=map(math.radians,(ad,el));a=np.array((math.sin(az)*math.cos(el),-math.cos(az)*math.cos(el),math.sin(el)))
 h=np.array((-a[1],a[0],0.));h/=np.linalg.norm(h); u=np.cross(a,h)
 q=(rim-axis);poly=np.stack((q@h,q@u),axis=1);lo=poly.min(0);hi=poly.max(0)
 U,V=np.meshgrid(np.linspace(lo[0]-.9,hi[0]+.9,144),np.linspace(lo[1]-1.,hi[1]+1.,98));qs=np.stack((U.ravel(),V.ravel()),axis=1);xyz=(axis+qs[:,0,None]*h+qs[:,1,None]*u+a*130)/1000.
 rv0=np.roll(poly,-1,axis=0);ev=rv0-poly;ds=np.where(abs(ev[:,1])<1e-8,1e-8,ev[:,1]);turn=((poly[:,1][None,:]>qs[:,1,None])!=(rv0[:,1][None,:]>qs[:,1,None]))
 inside=((np.sum(turn & (qs[:,0,None]<poly[:,0][None,:]+ev[:,0][None,:]*(qs[:,1,None]-poly[:,1][None,:])/ds[None,:]),axis=1)%2)==1)
 tally={key:{'ocular':0,'nominal_aperture_rays':int(inside.sum()),'missing_inside':0,'ocular_outside':0,'hidden_iris_ray_hits_behind_cornea':0} for key in ['E','F']}
 for p,aperture in zip(xyz,inside):
  for key,f,eye,iris in [('E',B[0],B[1],None),('F',F[0],F[1],F[2])]:
   fd=rv(f,p,-a); xd=[rv(tree,p,-a) for tree in eye];q=min([x for x in xd if x is not None],default=None)
   if q is None and fd is None and aperture:tally[key]['missing_inside']+=1
   if q is not None and (fd is None or q<fd):
    tally[key]['ocular']+=1
    if not aperture:tally[key]['ocular_outside']+=1
    if iris is not None:
     s=rv(iris,p,-a)
     # An unrefracted diagnostic, does not claim uncertainty-free optical projected area.
     # Count only rays where the first ocular surface is cornea, not opaque sclera.
     if s is not None and xd[1] is not None and xd[1]==q and s>q:tally[key]['hidden_iris_ray_hits_behind_cornea']+=1
 tally['delta_pct']=(tally['F']['ocular']/max(1,tally['E']['ocular'])-1)*100
 return tally
r={'file_sha256':hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest(),'source_sha256':X['base_sha'],'pose_active_B_before_qc':True,'exact_E_to_F_face_original_data_max_mm':float(np.max(np.linalg.norm(fb[0]-ff[0],axis=1))),
 'natively_closed_cold_reopen':True,'unpacked':not bpy.data.images and not bpy.data.libraries and not bpy.data.texts,'eyes':{}}
sections={}
for side in 'RL':
 L=X['optical_parts'][side];axis=np.array(L['axis_world_xyz_mm']);xz=axis[[0,2]]
 raw=view(E,'E24 | Optical shell '+side);keys={'cornea':'Corneal shell','sclera':'Scleral volume','iris':'Iris diaphragm','pupil':'Pupil baffle'}
 z={k:view(F,'F25 | '+v+' '+side) for k,v in keys.items()}
 qa={k:meshqa(v) for k,v in z.items()}
 rim=fb[0][group(mE,'E24 '+side+' | rim')]
 c={}
 for q,I in [('face→cornea',(ff,z['cornea'])),('face→sclera',(ff,z['sclera'])),('face→iris',(ff,z['iris'])),('face→pupil',(ff,z['pupil'])),('cornea→sclera',(z['cornea'],z['sclera'])),('cornea→iris',(z['cornea'],z['iris'])),('iris→sclera',(z['iris'],z['sclera'])),('pupil→sclera',(z['pupil'],z['sclera'])),('pupil→iris',(z['pupil'],z['iris']))]:
  pts,err=pair_contacts(*I)
  d=near_dist(pts[:,[0,2]],rim[:,[0,2]]) if len(pts) else np.array([]);m0=np.linalg.norm(pts[:,[0,2]]-xz,axis=1)
  c[q]={'actual_contact_points':len(pts),'unresolved_bvh_pairs':err,'max_from_E_rim_XZ_mm':float(max(d,default=0.)),'outside_.36mm_count':int(np.count_nonzero(d>.36)),'outside_.65mm_count':int(np.count_nonzero(d>.65)),
   'local_optical_radius_range_mm':[float(min(m0,default=0.)),float(max(m0,default=0.))],'samples_farthest_from_original_rim':pts[np.argsort(d)[-5:]].tolist()}
 # Sample real cornea thickness, rays through pupil bore, required inner opacity.
 y=np.linspace(0,math.tau,48,endpoint=False);d2=np.stack((np.cos(y),np.sin(y)),axis=1)
 tks=[];fails=[]
 irisgood=[];baffle=0;exitmiss=0
 for frac in [0.,.20,.40,.65,.82,.94]:
  for uu in (d2[:1] if frac==0. else d2):
   p=xz+frac*L['cornea_limit_mm']*uu;p=(p[0]/1000,-.12,p[1]/1000)
   hs=allhits(z['cornea'][2],p);ui=allhits(z['iris'][2],p);bb=allhits(z['pupil'][2],p);ss=allhits(z['sclera'][2],p)
   if len(hs)!=2:fails.append([frac,list(uu),hs])
   else:
    tks.append(hs[1]-hs[0])
    if ui and ui[0]>hs[1]:irisgood.append(ui[0]-hs[1])
    if not(ui or bb or ss):exitmiss+=1
 for frac in [0,.28,.52,.78,.935]:
  for uu in (d2[:1] if frac==0. else d2):
   Q=xz+uu*frac*L['iris_bore_radius_mm'];p=(Q[0]/1e3,-.12,Q[1]/1e3)
   ui=allhits(z['iris'][2],p);bb=allhits(z['pupil'][2],p)
   if not ui and bb:baffle+=1
 sc={}
 for key,ax,value in [('sag_geometry',0,float(L['painted']['legacy_geometric_apex_mm'][0])),('sag_iris_axis',0,float(xz[0])),('sag_toward_nose',0,float(xz[0]+(4.5 if side=='R' else -4.5))),('sag_lateral',0,float(xz[0]+(-4.5 if side=='R' else 4.5))),('axis_horizontal',2,float(xz[1])),('base_horizontal',2,26.5)]:
  sc[key]={'axis':'XYZ'[ax],'mm':value,'E_face':section(fb[0],fb[1],ax,value),'E_eye':section(raw[0],raw[1],ax,value),
   'F_face':section(ff[0],ff[1],ax,value), **{k:section(v[0],v[1],ax,value) for k,v in z.items()}}
 sections[side]=sc
 angles=[(0,0),(-32,0),(32,0),(-58,0),(58,0),(-72,1),(72,1),(-39,21),(39,-21)]
 vr={f'{a:+}az_{b:+}el':vis(rim,axis,a,b,(fb[2],[raw[2]]),(ff[2],[z['sclera'][2],z['cornea'][2]],z['iris'][2])) for a,b in angles}
 r['eyes'][side]={'topology':qa,'legacy_pigment_vs_geometric_apex':L['painted'],'axis_world_xyz_mm':axis.tolist(),'contacts':c,
  'corneal_two_surface_probe':{'n':len(tks), 'thickness_mm_axial_min_median_max':[float(min(tks,default=-1)),float(np.median(tks)) if tks else -1.,float(max(tks,default=-1))],'fails':fails},
  'air_equiv_chamber_nominal_iris_clearance_mm':[float(min(irisgood,default=-1)),float(np.median(irisgood)) if irisgood else -1.,float(max(irisgood,default=-1))],
  'forward_pupil_bore_ray_without_iris_and_onto_baffle':baffle,'expected_bore_rays':193,'axial_through_lens_without_any_subsequent_opaque_hit':exitmiss,'visibility':vr}
 def printf(s):
  print(s,flush=True)
 printf((side,[(k,v['boundary_edges'],v['nonincident_self_intersections']) for k,v in qa.items()]))
 printf((side,{k:(z['actual_contact_points'],z['outside_.36mm_count'],round(z['max_from_E_rim_XZ_mm'],4),z['local_optical_radius_range_mm']) for k,z in c.items()}))
 printf((side,r['eyes'][side]['corneal_two_surface_probe'],r['eyes'][side]['air_equiv_chamber_nominal_iris_clearance_mm'],baffle,exitmiss))
 printf((side,{k:{'E':q['E']['ocular'],'F':q['F']['ocular'],'emptyF':q['F']['missing_inside'],'delta':round(q['delta_pct'],3)} for k,q in vr.items()}))
(out/'F-audit.json').write_text(json.dumps(r,indent=2,ensure_ascii=False)); (out/'F-section-lines.json').write_text(json.dumps(sections,separators=(',',':'),ensure_ascii=False))
