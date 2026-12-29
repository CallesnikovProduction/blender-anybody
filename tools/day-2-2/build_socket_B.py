"""Private alternate B: integrated cervical socket, one mesh. Input is frozen A. Blender -b --disable-autoexec anatomy.blend -P build_socket_B.py -- <output_directory>."""
import bpy, sys, math, json, collections, hashlib
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from math import sin,cos,pi,sqrt
OUT=Path(sys.argv[-1]).resolve();sc=bpy.context.scene
C,N,F=[bpy.data.objects[s] for s in ['GenericCraniumClosure','GenericNeckShoulderWitness','ChippaFaceFit']]
def points(o):return [v.co.copy() for v in o.data.shape_keys.key_blocks[1].data]
def topo(o):return [tuple(f.vertices) for f in o.data.polygons]
c,n=points(C),points(N);cp,np=topo(C),topo(N)
assert len(c)==469 and len(n)==672 and C.data.shape_keys.key_blocks[1].value==1
def cols(o):return [tuple(d.color) for d in o.data.color_attributes['Color'].data]
cc,cn=cols(C),cols(N);tree=BVHTree.FromPolygons(c,cp,all_triangles=True)
vv=[];cl=[];faces=[];sectors=[];orig={};clip={};source_map={}
def vert(v,color):
 i=len(vv);vv.append(v.copy());cl.append(tuple(color));return i
def fac(f,k):
 if len(set(f))==3:faces.append(tuple(f));sectors.append(k)
def cv(i):
 if i not in orig:orig[i]=vert(c[i],cc[i]);source_map[orig[i]]=i
 return orig[i]
def mixcol(a,b,t):return [x*(1-t)+y*t for x,y in zip(a,b)]
ccx,ccy=.00021548,.0435
rx,ry=.0577,.0545
def metric(v):
 return ((v.x-ccx)/rx)**2+((v.y-ccy)/ry)**2-1 if v.z<-.020 else 2
def crossing(i,j):
 key=(min(i,j),max(i,j))
 if key in clip: return clip[key]
 # Solve exact ellipse-segment intersection in XY rather than linear interpolation of a quadratic scalar.
 a,b=c[i],c[j]; lo,hi=0.,1.; s=metric(a)>0
 for k in range(32):
  t=(lo+hi)/2
  if (metric(a.lerp(b,t))>0)==s:lo=t
  else:hi=t
 t=(lo+hi)/2;clip[key]=vert(a.lerp(b,t),mixcol(cc[i],cc[j],t))
 return clip[key]
for tri in cp:
 vals=[metric(c[i]) for i in tri];poly=[]
 for j,i in enumerate(tri):
  ii=tri[(j+1)%3]
  if vals[j]>=0:poly.append(cv(i))
  if (vals[j]>=0)!=(vals[(j+1)%3]>=0):poly.append(crossing(i,ii))
 if len(poly)>2:
  for j in range(1,len(poly)-1):fac((poly[0],poly[j],poly[j+1]),'closure')
def theta(p):return math.atan2(-(p.y-ccy)/ry,(p.x-ccx)/rx)%(2*pi)
cut=sorted(clip.values(),key=lambda i:theta(vv[i]));ts=[theta(vv[i]) for i in cut]
# Validate that every consecutive sorted cut pair really is a one-face edge of the chart.
counts=collections.Counter(tuple(sorted((f[j-1],f[j]))) for f in faces for j in range(3))
assert all(counts[tuple(sorted((cut[j-1],cut[j])))]==1 for j in range(len(cut)))
# Neck ring1..6. Preserve bottom four rings exactly; near first lateral points transitions are transverse.
neckidx={i:vert(n[i],cn[i]) for i in range(96,672)}
for tri in np:
 if min(tri)>=96:fac(tuple(neckidx[i] for i in reversed(tri)),'neck')
def interp(xs,t):
 k=(t%(2*pi))*96/(2*pi);j=int(k);w=k-j
 return xs[96+j].lerp(xs[96+(j+1)%96],w)
def rayz(x,y):
 p,_,_,_=tree.ray_cast((x,y,-.35),(0,0,1),.7)
 return p.z if p else None
def sample(e,t,s):
 p0=vv[e];p3=interp(n,t)
 radial=Vector((cos(t),-sin(t),0));radial.normalize()
 sample=rayz(p0.x+.002*radial.x,p0.y+.002*radial.y)
 slope=(p0.z-sample)/.002 if sample is not None else -.4
 slope=max(-2.2,min(.12,slope))
 # First derivative comes from the adjacent undisturbed underside. The cervical endpoint continues the lower neck tangent.
 p1=p0-.010*radial;p1.z=p0.z+.010*slope
 p4=interp(n[96:]+n[:96],t) # maps legacy row2 to row1 for interpolation
 tan=(p3-p4).normalized()
 p2=p3+.013*tan
 a=(1-s); return (a*a*a)*p0+3*a*a*s*p1+3*a*s*s*p2+s*s*s*p3
last=cut
for s in [.15,.34,.56,.78]:
 cur=[]
 for e,t in zip(cut,ts):
  j=int(t*96/(2*pi))%96;cur.append(vert(sample(e,t,s),mixcol(cl[e],cn[96+j],s)))
 for j in range(len(cur)):fac((last[j-1],last[j],cur[j]),'bridge');fac((last[j-1],cur[j],cur[j-1]),'bridge')
 last=cur
# Zipper two cyclic polygons using angular arclength. The seam wraps at 2pi, independently of tessellation density.
inner=[neckidx[96+i] for i in range(96)];it=[j*2*pi/96 for j in range(96)]
ia=ib=0
while ia<len(last) or ib<len(inner):
 nextA=ts[(ia+1)%len(last)]+(2*pi if ia+1>=len(last) else 0)
 nextB=it[(ib+1)%len(inner)]+(2*pi if ib+1>=len(inner) else 0)
 A=last[ia%len(last)]; B=inner[ib%len(inner)]
 if ia<len(last) and (ib==len(inner) or nextA<nextB):
  fac((A,last[(ia+1)%len(last)],B),'bridge');ia+=1
 else:
  fac((A,inner[(ib+1)%len(inner)],B),'bridge');ib+=1
# Coherent half-edge orientation. Start from retained source Closure exterior and propagate through welded topology.
by=collections.defaultdict(list)
for i,f in enumerate(faces):
 for a,b in zip(f,(f[1],f[2],f[0])):by[tuple(sorted([a,b]))].append((i,a<b))
assert max(map(len,by.values()))==2
sides={0:1};todo=[0]
while todo:
 i=todo.pop(); f=faces[i]
 for a,b in zip(f,(f[1],f[2],f[0])):
  for j,ascending in by[tuple(sorted([a,b]))]:
   if j==i:continue
   expected=sides[i] if (a<b)!=ascending else -sides[i]
   if j in sides:assert sides[j]==expected
   else:sides[j]=expected;todo.append(j)
assert len(sides)==len(faces)
faces=[f if sides[i]==1 else tuple(reversed(f)) for i,f in enumerate(faces)]
# Boundary samples to facial shell and torso base should be the only remaining one-face edges.
borders={v for edge,l in by.items() if len(l)==1 for v in edge}
assert borders=={orig[j] for j in range(36)}|{neckidx[j] for j in range(576,672)}
mesh=bpy.data.meshes.new('D22B_IntegratedCervicalSupport_mesh');mesh.from_pydata(vv,[],faces);mesh.update()
obj=bpy.data.objects.new('D22B_IntegratedCervicalSupport',mesh)
coll=bpy.data.collections.new('D22B | alternative continuous support');sc.collection.children.link(coll);coll.objects.link(obj)
material=C.data.materials[0];mesh.materials.append(material)
att=mesh.color_attributes.new(name='Color',type='BYTE_COLOR',domain='POINT');mesh.color_attributes.active_color=att
for p,clr in zip(att.data,cl):p.color=clr
for p in mesh.polygons:p.use_smooth=True
# Preserve the legacy custom blend with the fitted face at the 36 source rim vertices; do not copy normals onto displaced strips.
normsum=collections.defaultdict(lambda:Vector((0,0,0)))
for loop,normal in zip(C.data.loops,C.data.corner_normals):normsum[loop.vertex_index]+=normal.vector
mesh.update()
norm=[]
for loop in mesh.loops:
 vi=loop.vertex_index;ov=source_map.get(vi,-1);flat=mesh.vertices[vi].normal.copy()
 if 0<=ov<36:flat=normsum[ov].normalized()
 norm.append(flat)
mesh.normals_split_custom_set(norm)
for tag,ids in [('FaceRim_36_original_indices',[orig[i] for i in range(36)]),('Socket_boundary_'+str(len(cut)),cut),('Shoulder_base_open_96',inner if False else [neckidx[i] for i in range(576,672)])]:
 g=obj.vertex_groups.new(name=tag);g.add(ids,1,'REPLACE')
obj['role']='Provisional occiput and integrated cervicomental surface; one connected mesh, no internal cap in socket. Generic, not reconstructed neck.'
obj['interface']='Replaces GenericCraniumClosure + GenericNeckShoulderWitness. Facial mesh ChippaFaceFit remains as-is with 36 coordinate-matched rim points.'
for o in [C,N]:o.hide_render=True;o.hide_viewport=True;o.hide_set(True)
def topology_metrics(vs,ps):
 tr=BVHTree.FromPolygons(vs,ps,all_triangles=True)
 self_pairs={(min(i,j),max(i,j)) for i,j in tr.overlap(tr) if i<j and not(set(ps[i])&set(ps[j]))}
 es=collections.Counter(tuple(sorted((p[i-1],p[i]))) for p in ps for i in range(len(p)))
 area=[((vs[b]-vs[a]).cross(vs[d]-vs[a])).length*.5e6 for a,b,d in ps]
 return {'vertices':len(vs),'triangles':len(ps),'edges':len(es),'border_edges':sum(x==1 for x in es.values()),'edges_with_3plus_faces':sum(x>2 for x in es.values()),'tiny_faces_below_0.001_mm2':sum(x<.001 for x in area),'area_min_mm2':min(area),'non_neighbor_intersection_pairs':len(self_pairs),'first_self_pairs':list(sorted(self_pairs))[:10]}
comp=topology_metrics(vv,faces);comp['edge_winding_conflicts']=sum(1 for item in by.values() if len(item)==2 and ((item[0][1] == (sides[item[0][0]]>0))==(item[1][1] == (sides[item[1][0]]>0))))
comp['connected_components']=1;comp['clipped_ring_vertex_count']=len(cut);comp['interface_face_indices']={i:orig[i] for i in range(36)};comp['max_C_join_gap_mm']=max((vv[orig[i]]-c[i]).length for i in range(36))*1000
comp['neck_original_ids']={j:neckidx[j] for j in range(96,672)};comp['legacy_closure_surviving_vertex_ids']=orig
comp['sector_triangles']=dict(collections.Counter(sectors));comp['placement']='One connected component replacing provisional Closure + Neck. FaceFit outer boundary shares coordinates only. 36 open facial and 96 open shoulder boundary edges by design.'
# Original neck flipped, verify bridge across all boundaries by counting triangle neighbors; isolated cross-object face seams are expected and excluded.
tF=BVHTree.FromPolygons([v.co.copy() for v in F.data.vertices],topo(F),all_triangles=True)
tS=BVHTree.FromPolygons(vv,faces,all_triangles=True);fpts=[v.co.copy() for v in F.data.vertices];over=tS.overlap(tF);face=topo(F)
far=[(i,j) for i,j in over if min((vv[a]-fpts[b]).length for a in faces[i] for b in face[j])>1e-6]
comp['vs_FaceFit_nonsharedvertex_overlap_pairs']=len(far);comp['vs_FaceFit_examples']=far[:5]
(OUT/'socket_B_metrics.json').write_text(json.dumps(comp,indent=2))
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'anatomy_socket_B.blend'),compress=True)
