"""DAY-2-4 controlled orbital-interface candidate. Blender 4.3.2 and Blender's NumPy.
blender -b --disable-autoexec character-geometry.blend -P build_E.py -- outdir
No reference photography is accessed or embedded. All lengths below are nominal model millimetres.
"""
import bpy,json,sys,math,hashlib,collections,numpy as np
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
OUT=Path(sys.argv[-1]); OUT.mkdir(exist_ok=True)
sha=hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest()
assert sha=='8a79d8ca1a8962ca093db2ba64beb16080bab2512ea1e0d3e5c14d0669c54ec3'
B=next(x for x in bpy.data.scenes if x.name.startswith('01 |'));F=B.objects['ChippaFaceFit']
base=np.array([list(F.matrix_world@v.co) for v in F.data.vertices])*1000
fp=[tuple(p.vertices) for p in F.data.polygons]
face_tree=BVHTree.FromPolygons(base/1000,fp,all_triangles=True)
E=B.copy(); E.name='08 | E • Orbital interface'; E.use_fake_user=True
for c in list(E.collection.children):
 if F.name in c.all_objects:E.collection.children.unlink(c)
# Retain fixed cameras/rig/support/HEAD_GUIDES from B; candidate orbital geometry is isolated.
ec=bpy.data.collections.new('E24 | anatomy interface');E.collection.children.link(ec)
def marker(name,p):
 o=bpy.data.objects.new(name,None);ec.objects.link(o);o.empty_display_type='ARROWS';o.empty_display_size=.005;o.location=Vector(p)/1000;o.hide_render=True
 o['definition']='Legacy visible ocular insert proxy and -Y straight anterior reference vector, not center of rotation or observed gaze.'
 return o
def newmesh(name,vs,ps):
 m=bpy.data.meshes.new(name+' • mesh');m.from_pydata(np.asarray(vs)/1000,[],ps);m.update()
 o=bpy.data.objects.new(name,m);ec.objects.link(o)
 for poly in m.polygons:poly.use_smooth=True
 return o
def addgroup(o,name,ids):
 g=o.vertex_groups.new(name=name);g.add([int(i) for i in ids],1,'REPLACE')
order={}
for P in fp:
 for a,b in zip(P,P[1:]+P[:1]):order[(a,b)]=order.get((a,b),0)+1
nd=collections.defaultdict(set)
for a,b in order:nd[a].add(b);nd[b].add(a)
field=base.copy();vertices=list(field);face_polys=fp.copy();changed_ids=set();margin_info={};shell_info={}
neutral=bpy.data.materials.new('E24 | Neutral interface shell');neutral.diffuse_color=(.42,.42,.42,1);neutral.use_nodes=True
p=neutral.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(.42,.42,.42,1);p.inputs['Roughness'].default_value=.45;p.inputs['Specular IOR Level'].default_value=.34
for side,start in [('R',803),('L',1203)]:
 rim=list(range(start,start+64));canthi={rim[0],rim[32]}
 assert all(((a,b) in order)!=((b,a) in order) for a,b in zip(rim,rim[1:]+rim[:1]))
 front=base[rim]; old=B.objects['Eye aperture and iris • approximate '+side]
 axis=np.array(old.matrix_world@old.data.vertices[0].co)*1000;mid=axis.copy()
 guide=marker('E24 | Optical datum '+side,axis);guide['anterior direction']=(0.,-1.,0.)
 def term(xz):
  x=np.atleast_2d(xz)[:,0]-axis[0];z=np.atleast_2d(xz)[:,1]-axis[2]
  return np.stack((x,z,x*x,z*z),axis=1)
 A=term(front[:,[0,2]]);coeff=np.linalg.lstsq(A,front[:,1]+.20-axis[1],rcond=None)[0];coeff[2:]=np.clip(coeff[2:],.011,.052)
 def analytic(xz):return axis[1]+term(xz)@coeff
 # Margin area: original XZ aperture and exact original canthal vertices. One-hop blend only.
 angles=np.arange(64)*math.tau/64;w=np.sin(angles)**2
 dy=np.clip(.26*(analytic(front[:,[0,2]])-.20-front[:,1]),-.42,.42)*w
 for k,i in enumerate(rim):field[i,1]+=dy[k]
 exterior=set(j for i in rim for j in nd[i] if j not in rim)
 for j in sorted(exterior):
  ii=min(range(len(rim)),key=lambda i:np.linalg.norm(base[j,[0,2]]-front[i,[0,2]]));field[j,1]+=.31*dy[ii]
 changed=set(np.where(np.abs(field[:,1]-base[:,1])>1e-10)[0])&set(rim+list(exterior));changed_ids|=changed
 skin_rim=field[rim].copy()
 # Orbital contact margin is jointly designed in Y: anatomy remains in front of the globe at the lip,
 # and curls inward behind it at the very narrow inner seam. 0.1 mm nominal seating, not a bulk intersection.
 gate=np.maximum(0.,np.sin(angles)**2)
 shell_edge=skin_rim[:,1]+(.17+.07*gate)
 def ring_inter(values):
  # Half steps reach 128 columns for the separate shell. Linear periodic definition exactly honors the 64 measured margins.
  n=len(values); result=[]
  for j in range(2*n):
   i=j//2; result.append(values[i] if not j%2 else .5*(values[i]+values[(i+1)%n]))
  return np.array(result)
 outline=ring_inter(front[:,[0,2]]);rim_y=ring_inter(shell_edge);dr=outline-axis[[0,2]]
 correction=rim_y-analytic(outline)
 def anterior(r):
  xz=axis[[0,2]]+dr*r
  a=analytic(xz)+correction*(r**4*(5-4*r))
  return np.stack((xz[:,0],a,xz[:,1]),axis=1)
 # Added face ribbons: two independently addressable thin strips, sharing topology with original face.
 # Ends converge at original canthi; indices at the canthi never duplicate/coincide.
 ring1=[];ring2=[]
 for k,i in enumerate(rim):
  if i in canthi:ring1.append(i);ring2.append(i);continue
  t=math.sqrt(float(gate[k])); frac1=1.-.017*t;frac2=1.-.035*t
  q=anterior(frac1)[k*2].copy();q[1]-=.09+.03*t; ring1.append(len(vertices));vertices.append(q)
  q=anterior(frac2)[k*2].copy();q[1]+=.095;ring2.append(len(vertices));vertices.append(q)
 strip_start=len(face_polys);pband=[]
 for j,(A1,A2) in enumerate([(rim,ring1),(ring1,ring2)]):
  for k in range(64):
   k1=(k+1)%64; a,b,c,d=A1[k],A1[k1],A2[k1],A2[k]
   outward=(rim[k],rim[k1]) in order
   quad1=[a,b,c];quad2=[a,c,d]
   for tri in [quad1,quad2]:
    if len(set(tri))==3:
     face_polys.append(tuple(reversed(tri) if outward else tri));pband.append(len(face_polys)-1)
 # Front part of a globe: a broad differentiable cap, not a painted radial depression, plus a deliberately buried transition.
 # No invented back of globe/cornea and no double optical surface. Editable mesh has open posterior boundary by construction.
 ex=.064;ns=128;layers=32
 pv=[axis.tolist()];pp=[];last=None
 for i in range(1,layers+1):
  r=i/layers; vs=anterior(r); ids=list(range(len(pv),len(pv)+ns));pv.extend(vs.tolist())
  for j in range(ns):
   k=(j+1)%ns
   if last is None:pp.append((0,ids[j],ids[k]))
   else:pp.append((last[j],ids[j],ids[k]));pp.append((last[j],ids[k],last[k]))
  last=ids
 ext_end=axis[[0,2]]+dr*(1+ex); bydepth=[]
 for x,z in ext_end:
  h,n,i,d=face_tree.ray_cast((x/1000,-.12,z/1000),(0,1,0),.1)
  bydepth.append(h.y*1000+.58 if h is not None else -29.)
 depth_end=np.maximum(np.array(bydepth),rim_y+.63)
 for t in [.18,.42,.69,1.]:
  r=1+ex*t; xz=axis[[0,2]]+dr*r;yy=rim_y+(depth_end-rim_y)*(t*t*(3.-2.*t))
  ids=list(range(len(pv),len(pv)+ns));pv.extend(np.stack((xz[:,0],yy,xz[:,1]),axis=1).tolist())
  for j in range(ns):
   k=(j+1)%ns;pp.append((last[j],ids[j],ids[k]));pp.append((last[j],ids[k],last[k]))
  last=ids
 a,b,c=np.array(pv)[list(pp[0])]
 if np.cross(b-a,c-a)[1]>0:pp=[tuple(reversed(t)) for t in pp]
 eye=newmesh('E24 | Optical shell '+side,pv,pp);eye.data.materials.append(neutral)
 uv=eye.data.uv_layers.new(name='EYE_OPTIC_XZ')
 for lp in eye.data.loops:
  v=pv[lp.vertex_index];uv.data[lp.index].uv=(.5+(v[0]-axis[0])/32.,.5+(v[2]-axis[2])/32.)
 addgroup(eye,'Globe • provisional anterior sector',range(1+layers*ns))
 addgroup(eye,'Buried under lid • broadened edge collar',range(1+layers*ns,len(pv)))
 eye['rim state']='Projected anterior sector only (open posterior perimeter, no lens or inferential biological radius). Not watertight intentionally.'
 eye['axis']='see E24 | Optical datum '+side
 eye['material contract']='Single slot; EYE_OPTIC_XZ UV .5/ .5 at former iris proxy, world axes +X/+Z; 32mm per UV unit. Skin/contact separate.'
 upper=[k for k in range(1,32) if front[k,2] > float(np.median(front[:,2]))]
 # Both holes run in opposite winding relative to screen; distinguish high/low by their mean Z, not L/R labels.
 topc=list(range(1,32));botc=list(range(33,64));high,low=sorted([topc,botc],key=lambda q:float(front[q,2].mean()),reverse=True)
 margin_info[side]={'rim':rim,'first_exterior':sorted(exterior),'changed':sorted(changed),'canthi':sorted(canthi),
   'upper_ring1':[ring1[i] for i in high], 'upper_ring2':[ring2[i] for i in high],
   'lower_ring1':[ring1[i] for i in low], 'lower_ring2':[ring2[i] for i in low],
   'contact_ring1':ring1,'contact_ring2':ring2,'added_tris':pband,'axis_mm':axis.tolist()}
 shell_info[side]={'v':pv,'p':pp,'principal_front':axis.tolist(),'analytic_coeff':list(coeff),'expected_buried_margin_mm':.095,
                    'outer_ring_start':last[0], 'base_rim_world_mm':front.tolist()}
# Insert modified original-index vertices into same order; only appended triangles/vertices for the new margins.
vertices[:len(base)]=list(field)
candidate=newmesh('E24 | FaceFit and folded lid margins',vertices,face_polys)
for mat in F.data.materials:candidate.data.materials.append(mat)
for a,b in zip(candidate.data.polygons[:len(fp)],F.data.polygons):a.material_index=b.material_index;a.use_smooth=b.use_smooth
if 'Color' in F.data.color_attributes:
 old=F.data.color_attributes['Color'];att=candidate.data.color_attributes.new(name='Color',type=old.data_type,domain='POINT');candidate.data.color_attributes.active_color=att
 for i,k in enumerate(att.data):
  near=i if i<len(base) else min((j for a in margin_info.values() for j in a['rim']),key=lambda j:float(np.linalg.norm(base[j]-vertices[i])))
  k.color=old.data[near].color
if F.data.has_custom_normals:
 normals=[];nc=[v.vector.copy() for v in F.data.corner_normals]
 deformed=set(changed_ids)
 for p in candidate.data.polygons:
  changed=p.index>=len(fp) or bool(set(p.vertices)&deformed)
  for lp in p.loop_indices:normals.append((0,0,0) if changed else nc[lp])
 candidate.data.normals_split_custom_set(normals)
b=candidate.shape_key_add(name='Basis',from_mix=False)
t=candidate.shape_key_add(name='E24 | Designed eyelid depth',from_mix=False)
for i in changed_ids:b.data[i].co.y=base[i,1]/1000
t.value=1.0;t.slider_min=0.;t.slider_max=1.
# Only default value one is the designed contact. For valid before/after use the B scene, not interpolation.
candidate['usage']='Default key is one. Slot zero is legacy skin. First 1603 vertices preserve baseline indexes. Secondary shapes are untested; compare B as separate original scene.'
for side,v in margin_info.items():
 for k in ['rim','first_exterior','canthi','upper_ring1','upper_ring2','lower_ring1','lower_ring2','contact_ring2']:
  addgroup(candidate,'E24 '+side+' | '+k,v[k])
for q in E.view_layers:
 # Construction guide collection is preserved but hidden in default view like baseline.
 for a in q.layer_collection.children:
  if a.name.startswith('HEAD_GUIDES'):a.exclude=True
legacy=['Eye aperture and iris • approximate '+q for q in 'RL']
assert F.name not in E.objects and not any(l in E.objects for l in legacy)
assert all(np.linalg.norm(field[i]-base[i])<1e-10 for a in margin_info.values() for i in a['canthi'])
assert len(ec.objects)==5
report={'source_sha256':sha,'scene':E.name,'face':{'v':np.asarray(vertices).tolist(),'t':face_polys,'original_v':base.tolist(),'original_t':fp,'changed':sorted(changed_ids)},'margins':margin_info,'shells':shell_info}
(OUT/'E-geometry-index.json').write_text(json.dumps(report,separators=(',',':'),default=lambda x:x.item()))
bpy.context.window.scene=B
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str((OUT/'anatomy_E.blend').resolve()),compress=True)
