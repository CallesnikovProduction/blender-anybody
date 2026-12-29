"""Private/synthetic builder for DAY-2-6 crown hypotheses from exact F2. Blender 4.3.2 plus NumPy.
blender -b --disable-autoexec character-geometry.blend -P build_G.py -- output-directory
No reference media. Write only the output. Model units mm inside, m in scene.
"""
from pathlib import Path
import bpy,math,sys,json,collections,numpy as np,hashlib
from mathutils import Vector
here=Path(__file__).parent;sys.path.insert(0,str(here))
from d26_fields import shape,smooth
out=Path(sys.argv[-1]);out.mkdir(exist_ok=True)
sha=hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest()
assert sha=='fc141c6a777730809b71b3515bb1f2c05e81d12405b935b12a0e18c66ef64624'
S=next(s for s in bpy.data.scenes if s.name.startswith('11 |'))
FO=S.objects['F25 | FaceFit and folded lid margins'];SO=S.objects['D22 | D22B_IntegratedCervicalSupport']
assert list(FO.data.shape_keys.key_blocks.keys())==['Basis','E24 | Designed eyelid depth']
bpy.context.window.scene=S;bpy.context.view_layer.update()
def evalverts(o):
 d=o.evaluated_get(bpy.context.evaluated_depsgraph_get());return np.asarray([list((d.matrix_world@v.co)*1000.) for v in d.data.vertices])
def polygon(o):return [tuple(x.vertices) for x in o.data.polygons]
def frame_normal3(v,p):
 w=v[np.asarray(p)];n=np.cross(w[:,1]-w[:,0],w[:,2]-w[:,0]);return n
fv,sv=evalverts(FO),evalverts(SO);fp,sp=polygon(FO),polygon(SO)
def group_ids(o,name):
 g=o.vertex_groups[name];return [q.index for q in o.data.vertices if any(z.group==g.index for z in q.groups)]
rim=group_ids(SO,'FaceRim_36_original_indices'); rimset=set(rim)
match={i:int(np.argmin(np.linalg.norm(fv-sv[i],axis=1))) for i in rim}
assert len(match)==36 and len(set(match.values()))==36
def oneface(p,i,k):
 fi=[j for j,q in enumerate(p) if i in q and k in q]
 if len(fi)==1:return fi[0]
 return None
def facecols(p):
 x=collections.defaultdict(list)
 for i,pl in enumerate(p):
  for j in pl:x[j].append(i)
 return x
fl,sl=facecols(fp),facecols(sp)
def dnormalize(p):
 t=float(np.linalg.norm(p));return p/t if t>1e-10 else p
face_n=frame_normal3(fv,fp)
source_face_vnorm=np.asarray([list(FO.matrix_world.to_3x3()@n.normal) for n in FO.data.vertices])
# Native support uses a 36-column ring. Determine orientation & neighboring quad from exact frozen triangles.
bound={}
for i,P in enumerate(sp):
 for a,b in zip(P,P[1:]+P[:1]):
  if a in rimset and b in rimset:bound[a]=(b,i,next(x for x in P if x not in (a,b)))
assert len(bound)==36
inward={a:q for b,(a,i,q) in bound.items()}
squads={}
for a,(b,j,k) in bound.items():
 c,d=inward[b],inward[a];assert c==k
 second=next(i for i,pl in enumerate(sp) if set(pl)=={a,c,d});squads[a]=(j,second,b)
# G1: preserve photographic mask exactly; round upper support and replace only front-most affected quadrilateral strip.
x,y,z=sv.T
amp=12.8*np.exp(-((x+.64)/53)**2-((y-1.)/53)**2)*smooth(55.,79.,z)
# Even in unsplit columns no old coincident head/body seam coordinate changes.
for i in rim:amp[i]=0
ga=sv.copy();ga[:,2]+=amp
g1v=list(ga);g1p=list(sp);g1_patch_groups={}
point_meta={}
normA=frame_normal3(ga,sp)
for i in rim:
 q=inward[i]
 # Fix lower strip endpoints and all along the lower head: only top frontal support changes.
 if sv[i,2]<60:continue
 a,b=sv[i].copy(),ga[q].copy();forward=b-a
 # Local tangent acquired from adjacent boundary fan triangles also present in original FaceFit.
 ids=[k for k in fl[match[i]] if sum(j in set(match.values()) for j in fp[k])>=2]
 nh=dnormalize(np.sum([dnormalize(face_n[k]) for k in ids],axis=0))
 ls=[j for j in sl[q] if not any(a in rimset for a in sp[j])]
 ns=dnormalize(np.sum([dnormalize(normA[k]) for k in ls],axis=0))
 df0=-(nh[:2]@forward[:2])/max(.18,nh[2])
 df1=-(ns[:2]@forward[:2])/max(.23,ns[2])
 w=float(smooth(58.,77.,a[2]));dz=b[2]-a[2]
 m0=(1-w)*dz+w*np.clip(df0,-15,75)
 m1=(1-w)*dz+w*np.clip(df1,-7,max(2.,dz*.85))
 # Exponential tangent-ease preserves a steep last forehead tangent while never creating a roll above the roof.
 def profile(t):
  if dz>0 and m0>dz*1.04 and m1<dz*.97:
   kA,kB=.00001,14.
   for _ in range(24):
    k=(kA+kB)/2.;a0=m1+(dz-m1)*k/(1.-math.exp(-k))
    if a0<m0:kA=k
    else:kB=k
   return a[2]+m1*t+(dz-m1)*(1.-math.exp(-k*t))/(1.-math.exp(-k))
  m0a,m1a=np.clip([m0,m1],min(0,dz)*2-1,max(0,dz)*2+1)
  return (2*t**3-3*t*t+1)*a[2]+(t**3-2*t*t+t)*m0a+(-2*t**3+3*t*t)*b[2]+(t**3-t*t)*m1a
 coords=[(0.,i)]
 for t in [.044,.110,.230,.435,.690]:
  p=a+(b-a)*t;p[2]=profile(t)
  coords.append((t,len(g1v)));point_meta[len(g1v)]=(i,q,t);g1v.append(p)
 coords.append((1.,q));g1_patch_groups[i]=coords
dirty=set();newpol=[];parentmap=[]
for ia,(i,j,ib) in squads.items():
 if ia not in g1_patch_groups and ib not in g1_patch_groups:continue
 dirty.update((i,j))
 A=g1_patch_groups.get(ia,[(0.,ia),(1.,inward[ia])]);B=g1_patch_groups.get(ib,[(0.,ib),(1.,inward[ib])])
 # Cross-column zipper reuses unsplit outer lateral-to-patch edges, therefore no T-junction.
 p,q=0,0
 while p<len(A)-1 or q<len(B)-1:
  sa,sb=A[p][1],B[q][1]; ta=A[p+1][0] if p<len(A)-1 else math.inf;tb=B[q+1][0] if q<len(B)-1 else math.inf
  if tb<=ta:
   newpol.append((sa,sb,B[q+1][1]));parentmap.append(i);q+=1
  else:
   newpol.append((sa,sb,A[p+1][1]));parentmap.append(j);p+=1
g1p=[t for i,t in enumerate(sp) if i not in dirty]+newpol
g1f_orig=[i for i in range(len(sp)) if i not in dirty]+parentmap
assert len(g1p)==len(g1f_orig)
g1v=np.asarray(g1v)
# G2 retains both topologies. A shared, smooth derivative field moves a limited upper extension back.
g2f,g2s=shape(fv,'G2'),shape(sv,'G2')
assert np.max(np.abs(g2f[fv[:,2]<=55]-fv[fv[:,2]<=55]))==0
assert np.max(np.abs(g2s[sv[:,2]<=55]-sv[sv[:,2]<=55]))==0
def clone_scene(tag):
 scene=S.copy();scene.name={'G1':'12 | G1 • Continuous support vault','G2':'13 | G2 • Posterior redistribution'}[tag];scene.use_fake_user=True
 for c in list(scene.collection.children):
  if c.name=='DAY-2-5 | editable F head':
   scene.collection.children.unlink(c)
   cc=bpy.data.collections.new('D26 | '+tag+' editable head');scene.collection.children.link(cc)
   exclude={SO} if tag=='G1' else {SO,FO}
   for o in c.objects:
    if o not in exclude:cc.objects.link(o)
   for child in c.children:
    if not any(o in exclude for o in child.all_objects):cc.children.link(child)
    else:
     keep=[o for o in child.all_objects if o not in exclude]
     for o in keep:cc.objects.link(o)
   assert len(cc.all_objects)==(11 if tag=='G1' else 10)
   return scene,cc
 raise RuntimeError('No editable source collection')
def link_groups(o,ref):
 for group in ref.vertex_groups:
  dst=o.vertex_groups.new(name=group.name);dst.add(group_ids(ref,group.name),1.,'REPLACE')
def new_group(o,n,ids):
 g=o.vertex_groups.new(name=n); ii=list(map(int,ids))
 if ii:g.add(ii,1.,'REPLACE')
def set_new_support(col,tag,pts,tri,source_indices,ptmap,fx=None):
 mesh=bpy.data.meshes.new('D26 | '+tag+' support mesh');mesh.from_pydata(pts/1000.,[],tri);mesh.update()
 ob=bpy.data.objects.new('D26 | '+tag+' cervical and cranial support',mesh);col.objects.link(ob)
 for m in SO.data.materials:mesh.materials.append(m)
 old=SO.data.color_attributes['Color'];A=mesh.color_attributes.new(name='Color',domain='POINT',type=old.data_type);mesh.color_attributes.active_color=A
 for i in range(len(pts)):
  if i<len(sv):A.data[i].color=old.data[i].color
  else:
   x,y,t=ptmap[i];A.data[i].color=tuple((1.-t)*a+t*b for a,b in zip(old.data[x].color,old.data[y].color))
 for P,m in zip(mesh.polygons,source_indices):P.material_index=SO.data.polygons[m].material_index;P.use_smooth=SO.data.polygons[m].use_smooth
 link_groups(ob,SO);new_group(ob,'D26 crown below constraint • protected',np.flatnonzero(sv[:,2]<=55.0));new_group(ob,'D26 vault • editable',np.flatnonzero(pts[:,2]>55))
 if ptmap:new_group(ob,'D26 upper tangent-ease strip • new',ptmap)
 top=facecols(tri);ns=frame_normal3(pts,tri);oldCorner=[q.vector.copy() for q in SO.data.corner_normals];delta=np.linalg.norm(pts[:len(sv)]-sv,axis=1)
 fs=dnormalize if False else None
 shared={}
 for i,k in match.items():
  if sv[i,2]<55-1e-6:continue
  if tag=='G1':
   shared[i]=dnormalize(source_face_vnorm[k])
  else:
   fu=frame_normal3(fx,fp)
   nA=dnormalize(np.sum([dnormalize(fu[l]) for l in fl[k]],axis=0))
   nB=dnormalize(np.sum([dnormalize(ns[l]) for l in top[i]],axis=0));shared[i]=dnormalize(nA+nB)
 normals=[]
 for p0,pold in zip(mesh.polygons,source_indices):
  oldp=SO.data.polygons[pold];source_loop=dict(zip(oldp.vertices,oldp.loop_indices))
  for li in p0.loop_indices:
   i=mesh.loops[li].vertex_index
   if i in shared:normals.append(tuple(shared[i]))
   elif i<len(sv) and delta[i]<1e-7 and i in source_loop and tuple(p0.vertices)==tuple(oldp.vertices):
    normals.append(tuple(oldCorner[source_loop[i]]))
   else:normals.append((0,0,0))
 mesh.normals_split_custom_set(normals)
 ob['D26 method']='Topological tangent-ease strip across original split; lower F2 preserved' if tag=='G1' else 'Constrained posterior mass redistribution without changed topology; centre-plane unchanged'
 ob['Editable seam']='36 existing boundary vertices preserved as source IDs; paired counterparts are coordinate-matched, not welded. Neck/body remain provisional.'
 return ob,shared
a,ac=clone_scene('G1');o,_=set_new_support(ac,'G1',g1v,g1p,g1f_orig,point_meta)
b,bc=clone_scene('G2');o,sh=set_new_support(bc,'G2',g2s,sp,list(range(len(sp))),{},g2f)
Fc=FO.copy();Fc.data=FO.data.copy();Fc.name='D26 | G2 upper forehead and inherited FaceFit';bc.objects.link(Fc)
key=Fc.shape_key_add(name='D26 | upper bridge • posterior-supported shape',from_mix=False)
basis=Fc.data.shape_keys.key_blocks['Basis'];key.relative_key=basis
for i,d in enumerate(g2f-fv):
 key.data[i].co=basis.data[i].co+Vector(d/1000.)
key.value=1.0; key.slider_min=0.;key.slider_max=1.
new_group(Fc,'D26 exact upper bridge changed mask',np.flatnonzero(np.linalg.norm(g2f-fv,axis=1)>1e-8))
sharedf={match[i]:v for i,v in sh.items()}
n=[]
for p in Fc.data.polygons:
 for i in p.loop_indices:
  j=Fc.data.loops[i].vertex_index;n.append(tuple(sharedf[j]) if j in sharedf else (0.,0.,0.))
Fc.data.normals_split_custom_set(n)
# Light fixtures and 8 ocular objects reused byte-for-byte; no participant names/photo references baked here.
bpy.context.window.scene=S
context={'base_sha':sha,'baseline_scene':S.name,'baseline_face':FO.name,'baseline_support':SO.name,
 'face_source_v':fv.tolist(),'support_source_v':sv.tolist(),'support_source_p':sp,'face_source_p':fp,'paired_support_to_face_index':match,
 'G1':{'face_object':FO.name,'support_object':'D26 | G1 cervical and cranial support','scene':a.name,'face_v':fv.tolist(),'s_v':g1v.tolist(),'s_p':g1p,
  'new_rows_vids':list(point_meta),'face_exact_reused':True,'meshed_upper_band_parent_indices':sorted(dirty)},
 'G2':{'face_object':Fc.name,'support_object':'D26 | G2 cervical and cranial support','scene':b.name,'face_v':g2f.tolist(),'s_v':g2s.tolist(),'s_p':sp,'face_exact_reused':False}}
(out/'G-geometry-index.json').write_text(json.dumps(context,separators=(',',':'),default=lambda q:q.item()))
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str((out/'anatomy_G.blend').resolve()),compress=True)
