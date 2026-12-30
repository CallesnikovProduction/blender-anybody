"""Generic, reversible pinna attachment and closed presentation base on an isolated human bust.
No reference measurements, no alteration to head, face, skin geometry or historical scenes."""
import bpy, math, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

def mul(x,y):return np.cross(x,y)
def normalized(x):return x/np.linalg.norm(x)
def verts(o,eval=False):
 if eval:o=o.evaluated_get(bpy.context.evaluated_depsgraph_get())
 return np.array([o.matrix_world@v.co for v in o.data.vertices],float)
def triangles(o):return np.array([tuple(p.vertices) for p in o.data.polygons],int)
def indices(o,group):
 g=o.vertex_groups[group];return [v.index for v in o.data.vertices if any(q.group==g.index for q in v.groups)]
def ordered_loop(o,ids):
 h=set(ids);adj={i:[] for i in h}
 for e in o.data.edges:
  a,b=e.vertices
  if a in h and b in h:adj[a].append(b);adj[b].append(a)
 if any(len(v)!=2 for v in adj.values()):raise ValueError('Expected a simple boundary loop')
 out=[min(h),min(adj[min(h)])]
 while len(out)<len(h):out.append(next(i for i in adj[out[-1]] if i!=out[-2]))
 return np.array(out)
def smooth(a,b,x):
 v=np.clip((x-a)/(b-a),0,1);return v*v*(3-2*v)
def closed(v,f):
 t=np.array(f);s=np.linalg.det(v[t]).sum()/6.
 if s<0:t=t[:,::-1].copy()
 return t.tolist()

def create(name,coll,V,F,skin,color=None):
 m=bpy.data.meshes.new(name+' mesh');m.from_pydata(V.tolist(),[],F);m.update()
 o=bpy.data.objects.new(name,m);coll.objects.link(o)
 m.materials.append(skin)
 for q in m.polygons:q.use_smooth=True
 if color is not None:
  at=m.color_attributes.new(name='Color',type='BYTE_COLOR',domain='POINT')
  for k,c in enumerate(color):at.data[k].color=c
 return o
def side_sample(T,V,F,colors,xsign,y,z):
 hits=[]
 for i,(tree,name) in enumerate(T):
  p=Vector((xsign*.24,y,z));q,n,j,d=tree.ray_cast(p,(-xsign,0,0),.50)
  if q is not None:hits.append((d,np.array(q),i,j))
 if not hits:raise ValueError('Ear chart escapes the existing side of the head')
 _,q,i,j=min(hits,key=lambda u:u[0])
 cc=None
 if colors[i] is not None:
  a=V[i][F[i][j]];A=np.column_stack((a[1]-a[0],a[2]-a[0]));s,t=np.linalg.lstsq(A,q-a[0],rcond=None)[0]
  cc=(1-s-t)*colors[i][F[i][j][0]]+s*colors[i][F[i][j][1]]+t*colors[i][F[i][j][2]]
  cc=np.clip(cc,0,1)
 return q,cc

def build_pinna(scene,prefix,coll,side,head,face):
 sign=-1 if side=='R' else 1
 ir=[scene.objects[f'{prefix} | Iris diaphragm {s}'] for s in 'RL']
 cc=np.array([np.mean(verts(o)[:128],0) for o in ir]);IPD=np.linalg.norm(cc[0,[0,2]]-cc[1,[0,2]])
 height=.91*IPD;width=.49*height
 center_z=cc[:,2].mean()-.36*height
 hc=verts(head);rim=hc[indices(head,'FaceRim_36_original_indices')]
 sel=rim[(rim[:,0]*sign>np.max(rim[:,0]*sign)*.55)&(rim[:,2]<center_z+height*.65)&(rim[:,2]>center_z-height*.70)]
 if len(sel)==0:raise ValueError('No support side anchor')
 center_y=float(np.max(sel[:,1])+.53*width)
 P=.20*height;S=[head,face];V=[verts(o,True) for o in S];F=[triangles(o) for o in S]
 T=[(BVHTree.FromPolygons(v,f,all_triangles=True),o.name) for v,f,o in zip(V,F,S)]
 colors=[]
 for o in S:
  at=o.data.color_attributes.get('Color');colors.append(np.array([c.color for c in at.data]) if at and at.domain=='POINT' else None)
 SAMPLES=96;N=20;th=np.linspace(0,math.tau,SAMPLES,endpoint=False)
 # side chart: posterior u positive, superior v positive. Wider superior cartilage, small lower lobule.
 def form(r,t,front):
  u=r*np.cos(t);z0=r*np.sin(t)
  W=width*.5*(1+.19*z0-.11*z0*z0)
  y=center_y+W*u+.105*height*z0
  z=center_z+.50*height*z0
  q,col=side_sample(T,V,F,colors,sign,y,z)
  # Hollow concha emerging from anterior attachment; outer helix and antihelix as true relief.
  post=smooth(-.84,.65,u)
  root=smooth(.62,.96,-u)*(1-.27*smooth(.6,1.,abs(z0)))
  lower=smooth(.50,.98,-z0)
  back=P*(.27+.43*post-.47*root-.17*lower)
  helix=.26*P*np.exp(-((r-.86)/.115)**2)*(1-.66*root)
  anti=.17*P*np.exp(-((r-.49)/.16)**2)*smooth(-.54,.15,u)*(1-.72*lower)
  bowl=.22*P*np.exp(-((u+.21)/.37)**2-((z0+.13)/.46)**2)
  trag=.18*P*np.exp(-((u+.68)/.16)**2-((z0+.12)/.21)**2)
  lobe=.10*P*np.exp(-((z0+.80)/.22)**2-(u/.45)**2)
  thickness=P*(.21+.14*(1-r*r))+helix+anti+trag+lobe-bowl
  thickness=max(thickness,.09*P)
  thickness*=1-.46*smooth(.88,1.,r)
  off=back+thickness if front else back
  # Native attachment is on the anterior iris-like cartilage root, never a free floating sticker.
  q[0]+=sign*off
  return q,col if col is not None else np.array((.45,.33,.29,1.))
 v=[];cols=[];f=[]
 for isfront in (True,False):
  pole=len(v);point,c=form(0.,0.,isfront);v.append(point);cols.append(c)
  beg=len(v)
  for z in np.linspace(1/N,1,N):
   for t in th:
    point,c=form(float(z),float(t),isfront);v.append(point);cols.append(c)
  for i in range(SAMPLES):f.append([pole,beg+i,beg+(i+1)%SAMPLES][::1 if isfront else -1])
  for a in range(N-1):
   x=beg+a*SAMPLES;y=x+SAMPLES
   for i in range(SAMPLES):
    j=(i+1)%SAMPLES
    f.extend([q[::1 if isfront else -1] for q in ([x+i,y+i,y+j],[x+i,y+j,x+j])])
  if isfront:ring_front=np.arange(beg+(N-1)*SAMPLES,beg+N*SAMPLES)
  else:ring_back=np.arange(beg+(N-1)*SAMPLES,beg+N*SAMPLES)
 for i in range(SAMPLES):
  j=(i+1)%SAMPLES;f.extend([[int(ring_front[i]),int(ring_back[i]),int(ring_back[j])],[int(ring_front[i]),int(ring_back[j]),int(ring_front[j])]])
 v=np.asarray(v);f=closed(v,f)
 mat=head.material_slots[0].material;o=create(f'{prefix} | External pinna {side}',coll,v,f,mat,np.array(cols))
 o['design_scope']='Generic human cartilaginous relief: ear outline not observed. Optional independently hideable prior; not identity-specific.'
 return o,{'center_yz_m':[center_y,center_z],'nominal_height_width_m':[height,width],'outward_projection_scale_m':P,'vertices':len(v),'faces':len(f)}

def build_base(scene,prefix,coll,head):
 loop=ordered_loop(head,indices(head,'Shoulder_base_open_96'));V=verts(head);edge=V[loop];d=np.median(np.linalg.norm(np.roll(edge,-1,axis=0)-edge,axis=1));cen=edge.mean(0)
 col0=head.data.color_attributes.get('Color');co=np.array([col0.data[i].color for i in loop]) if col0 else None
 A=[];C=[];F=[];n=len(loop)
 # Curved return in a separate underside cap. Boundary equals the inherited open ring.
 for r,h in [(1.,0.),(.987,.46),(.94,.70),(.81,.83),(.60,.87),(.32,.88),(.12,.88)]:
  v=edge.copy() if r==1. and h==0. else cen+r*(edge-cen);v[:,2]-=h*d
  A.extend(v)
  if co is not None:C.extend(co)
 for k in range(6):
  for i in range(n):
   j=(i+1)%n;F.extend([[k*n+i,k*n+j,(k+1)*n+j],[k*n+i,(k+1)*n+j,(k+1)*n+i]])
 if co is not None:C.append(co.mean(0))
 A.append(cen+np.array([0,0,-.88*d]))
 for i in range(n):F.append([6*n+i,6*n+(i+1)%n,7*n])
 # Ensure underside normals toward -Z. Open edge is intentionally joined to the identical inherited rim.
 aa=np.array(A);ff=np.array(F);nrm=np.cross(aa[ff[:,1]]-aa[ff[:,0]],aa[ff[:,2]]-aa[ff[:,0]])
 if nrm[:,2].sum()>0:ff=ff[:,::-1]
 q=create(f'{prefix} | Bust underside closure',coll,aa,ff,head.material_slots[0].material,np.array(C) if C else None)
 q['design_scope']='Closed presentation only; no inferred torso/body size.'
 return q,{'boundary_count':len(loop),'root_matches_inherited':bool(np.array_equal(aa[:len(loop)],edge)),'maximum_downward_extent_m':.88*d}
def apply_cranial_continuity(scene,prefix='D29',ears=True,close_base=True):
 if not scene.name.startswith('15 |'):raise ValueError('Use isolated scene 15')
 w=bpy.context.window;prior=w.scene;w.scene=scene
 bpy.context.view_layer.update()
 head=scene.objects[f'{prefix} | Cranial vault and cervical support'];face=scene.objects[f'{prefix} | FaceFit and folded lid margins']
 if any(scene.objects.get(f'{prefix} | {n}') for n in ('External pinna R','External pinna L','Bust underside closure')):raise ValueError('Duplicate extension')
 result={}
 try:
  if ears:
   coll=bpy.data.collections.new(f'{prefix} | Ears • anatomical prior');scene.collection.children.link(coll)
   for s in 'RL':
    q,j=build_pinna(scene,prefix,coll,s,head,face);result['pinna_'+s]=dict(j,name=q.name)
  if close_base:
   coll=bpy.data.collections.new(f'{prefix} | Bust base • presentation closure');scene.collection.children.link(coll)
   q,j=build_base(scene,prefix,coll,head);result['base']=dict(j,name=q.name)
  return result
 finally:w.scene=prior
