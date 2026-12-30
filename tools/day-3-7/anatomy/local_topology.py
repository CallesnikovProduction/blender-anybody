"""Conforming refinement restricted to the two vestibular disks, deterministic edge enumeration. Native geometry stays the same piecewise surface; no visual acceptance implied."""
import bpy,numpy as np,collections,hashlib
from mathutils.bvhtree import BVHTree
FACE='FaceFit and folded lid margins'
def edges(T):
 e=collections.defaultdict(list)
 for i,t in enumerate(T):
  for a,b in zip(t,np.roll(t,-1)):e[tuple(sorted((int(a),int(b))))].append(i)
 return e
def geometry(P,T):
 X=P[T];N=np.cross(X[:,1]-X[:,0],X[:,2]-X[:,0]);A=np.linalg.norm(N,axis=1);return A,N/np.maximum(A[:,None],1e-30)
def quality(P,ts):
 X=P[np.array(ts)];a=np.linalg.norm(np.cross(X[:,1]-X[:,0],X[:,2]-X[:,0]),axis=1);l=np.sum(np.linalg.norm(np.roll(X,-1,axis=1)-X,axis=2)**2,axis=1);return np.min(2*np.sqrt(3)*a/np.maximum(l,1e-30))
def native(o):
 e=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=e.to_mesh()
 try:
  m.calc_loop_triangles();P=np.array([tuple(e.matrix_world@v.co)for v in m.vertices]);T=np.array([tuple(t.vertices)for t in m.loop_triangles]);mat=np.array([m.polygons[t.polygon_index].material_index for t in m.loop_triangles]);assert len(m.polygons)==len(T);return P,T,mat
 finally:e.to_mesh_clear()
def tree(p,t):return BVHTree.FromPolygons(p.tolist(),t.tolist(),all_triangles=True)
def nonincident(X,T):
 a=[set(t)for t in T];return {(i,j)for i,j in X.overlap(X)if i<j and not a[i]&a[j]}
def attr_values(a):
 k={'FLOAT':'value','FLOAT_VECTOR':'vector','BYTE_COLOR':'color','FLOAT_COLOR':'color','INT':'value','BOOLEAN':'value','FLOAT2':'vector'}[a.data_type];return k,np.array([getattr(d,k)if k=='value'else tuple(getattr(d,k))for d in a.data])
def fingerprint(p,T,mat):
 h=hashlib.sha256();h.update(p.astype('<f8').tobytes());h.update(T.astype('<i8').tobytes());h.update(mat.astype('<i8').tobytes());return h.hexdigest()
def make_topology(P,T,cores):
 N=len(P);F=len(T);E=edges(T);boundary=[e for e,fs in E.items()if len(fs)==1];patches=[set(np.flatnonzero(np.isin(T,core).any(1)).tolist())for core in cores];assert len(patches)==2 and all(len(q)==14 for q in patches) and not patches[0]&patches[1];mids=sorted(e for e,fs in E.items()if len(fs)==2 and any(set(fs)<=q for q in patches));assert len(mids)==34;mid={e:N+i for i,e in enumerate(mids)};V=np.vstack([P,np.array([P[list(e)].mean(0)for e in mids])]);parents=list(range(F));TT=T.tolist()
 for i,t in enumerate(T):
  t=list(map(int,t));mm=[mid.get(tuple(sorted((t[j],t[(j+1)%3]))))for j in range(3)];count=sum(v is not None for v in mm)
  if not count:continue
  if count==1:
   j=next(j for j in range(3)if mm[j] is not None);a,b,d=[t[(j+k)%3]for k in range(3)];h=mm[j];sub=[[a,h,d],[h,b,d]]
  elif count==2:
   j=next(j for j in range(3)if mm[j] is None);a,b,d=[t[(j+k)%3]for k in range(3)];h,k=mm[(j+1)%3],mm[(j+2)%3];s1=[[h,d,k],[a,b,h],[a,h,k]];s2=[[h,d,k],[a,b,k],[b,h,k]];sub=max((s1,s2),key=lambda q:quality(V,q))
  else:
   a,b,d=t;h,j,k=mm;sub=[[a,h,k],[h,b,j],[k,j,d],[h,j,k]]
  TT[i]=sub[0]
  for child in sub[1:]:TT.append(child);parents.append(i)
 TT=np.asarray(TT,dtype=int);parent=np.asarray(parents);EE=edges(TT);NE=np.asarray(sorted(EE),dtype=int);assert set(boundary)=={e for e,fs in EE.items()if len(fs)==1};return V,TT,parent,NE,mids,boundary

def apply_local_t0(scene,prefix,c):
 if not scene.name.startswith('23 |'):raise ValueError('Isolated S23 required')
 w=bpy.context.window;prev=w.scene;w.scene=scene;bpy.context.view_layer.update();o=scene.objects[prefix+' | '+FACE];old=o.data;new=None
 try:
  if set(o.users_scene)!={scene} or old.users!=1 or not old.shape_keys or o.modifiers or not old.shape_keys.use_relative or old.shape_keys.animation_data or old.has_custom_normals or old.uv_layers:raise ValueError('Unexpected/shared face')
  P,T,mat=native(o);N=len(P);F=len(T);assert len(old.polygons)==F and len(old.vertices)==N and all(not k.vertex_group and k.relative_key==old.shape_keys.key_blocks[0]for k in old.shape_keys.key_blocks)
  V,TT,parent,NE,mids,boundary=make_topology(P,T,c['cores']);newmat=mat[parent];pa=np.asarray(mids,dtype=int);midset={tuple(e):N+i for i,e in enumerate(mids)};oldE=edges(T);newE=edges(TT)
  def interp(a):a=np.asarray(a);return np.concatenate([a,a[pa].mean(axis=1)],axis=0)
  assert (len(V),len(TT),len(NE))==(1885,3608,5494) and len(boundary)==164 and np.array_equal(V[:N],P)
  A,n=geometry(P,T);B,u=geometry(V,TT);sums=np.bincount(parent,weights=B,minlength=F);normal0=np.sum(u*n[parent],axis=1);assert min(B)>1e-14 and max(abs(sums/A-1))<1e-5 and min(normal0)>.99999
  oldtree,newtree=tree(P,T),tree(V,TT);assert not nonincident(oldtree,T) and not nonincident(newtree,TT)
  contacts={};contact_parents=set();contact_pairs={}
  for x in scene.objects:
   if x==o or x.type!='MESH' or not x.name.startswith(prefix+' | '):continue
   p,t,_=native(x);C=tree(p,t);z=set(oldtree.overlap(C));q=set(newtree.overlap(C));qp={(int(parent[i]),j)for i,j in q};contact_parents|={i for i,j in z}
   if z or q:contacts[x.name]={'old_pairs':len(z),'child_pairs':len(q),'mapped_pairs':len(qp),'added':len(qp-z),'lost':len(z-qp)};contact_pairs[x.name]=[list(k)for k in sorted(z)]
   if qp!=z:raise ValueError(('Mapped external contact',x.name,contacts[x.name]))
  host=set();attach={}
  for x in scene.objects:
   if x.type!='CURVES' or not x.name.startswith(prefix+' | '):continue
   ti=np.array([v.value for v in x.data.attributes['d33_attach_triangle'].data]);ow=x.data.attributes.get('d33_attach_owner');fi=np.ones(len(ti),bool)if ow is None else np.array([a.value for a in ow.data])==0;ids=ti[fi];host.update(int(i)for i in ids);attach[x.name]=int(len(ids))
  assert len(host)==291 and np.array_equal(TT[sorted(host)],T[sorted(host)]) and not set(contact_parents)&set(np.flatnonzero(np.bincount(parent,minlength=F)>1))
  patch0=np.flatnonzero(np.bincount(parent,minlength=F)>1);assert len(patch0)==28 and np.array_equal(TT[:F][~np.isin(np.arange(F),patch0)],T[~np.isin(np.arange(F),patch0)])
  patches=[set(np.flatnonzero(np.isin(T,core).any(1)).tolist())for core in c['cores']]
  local_boundary=[e for q in patches for e,fs in oldE.items() if len(set(fs)&q)==1]
  assert len(local_boundary)==16
  patch_ids=sorted(set(T[patch0].ravel()));assert len(patch_ids)==24
  Kold=old.shape_keys.key_blocks;meta=[(k.name,np.array([tuple(v.co)for v in k.data]),k.value,k.slider_min,k.slider_max,k.interpolation,k.relative_key.name,k.vertex_group,k.mute)for k in Kold];states=[]
  for a,b,n,p in ((1.,1.,1.,0.),(0.,1.,1.,0.),(1.,0.,1.,0.),(0.,0.,1.,0.),(1.,1.,1.,.5),(1.,1.,1.,1.),(1.,1.,0.,0.)):
   Kold[1].value=a;Kold[2].value=b;Kold[4].value=n;Kold[3].value=p;bpy.context.view_layer.update();states.append((a,b,n,p,interp(native(o)[0])))
  for name,karr,val,sm,sx,intr,rel,vg,mute in meta:Kold[name].value=val
  bpy.context.view_layer.update();assert np.array_equal(native(o)[0],P)
  raw=np.array([tuple(v.co)for v in old.vertices]);raw_new=interp(raw);slots=[(m.link,m.material)for m in o.material_slots];mats=list(old.materials);active_group=o.vertex_groups.active_index;active_key=o.active_shape_key_index;groups=[]
  for g in o.vertex_groups:
   a=np.zeros(N);entries=[]
   for v in old.vertices:
    for k in v.groups:
     if k.group==g.index:a[v.index]=k.weight;entries.append((v.index,k.weight))
   groups.append((g.name,g.lock_weight,entries,interp(a)))
  attrs={}
  for at in old.attributes:
   if at.name.startswith('.') or at.name in ('position','material_index','sharp_face','sharp_edge'):continue
   if at.domain!='POINT' or at.data_type not in ('FLOAT','FLOAT_VECTOR','FLOAT_COLOR','BYTE_COLOR','INT','BOOLEAN','FLOAT2'):raise ValueError('Unmapped attribute '+at.name)
   k,v=attr_values(at)
   if at.data_type in ('INT','BOOLEAN') and np.any(v[pa[:,0]]!=v[pa[:,1]]):raise ValueError('Discrete midpoint '+at.name)
   attrs[at.name]=(at.data_type,k,v,interp(v))
  # Blender may canonicalize edge endpoint orientation during update. Freeze its
  # actual ordered representation, verify the unique graph, then replay it.
  requested=np.asarray(c.get('edge_order',NE.tolist()),dtype=int)
  assert len(requested)==len(NE) and {tuple(sorted(e)) for e in requested}=={tuple(e) for e in NE}
  new=bpy.data.meshes.new(old.name+' • local vestibular children');new.from_pydata(raw_new.tolist(),requested.tolist(),TT.tolist());new.update()
  native_edges=np.asarray([tuple(e.vertices)for e in new.edges],dtype=int)
  assert len(native_edges)==len(NE) and {tuple(sorted(e)) for e in native_edges}=={tuple(e) for e in NE}
  if 'edge_order' in c:assert np.array_equal(native_edges,requested),'Frozen native ordered edge replay differs'
  else:
   bpy.data.meshes.remove(new);new=bpy.data.meshes.new(old.name+' • local vestibular children');new.from_pydata(raw_new.tolist(),native_edges.tolist(),TT.tolist());new.update()
   assert np.array_equal(np.asarray([tuple(e.vertices)for e in new.edges],dtype=int),native_edges),'Native ordered edge replay not fixed point'
  NE=native_edges
  for m in mats:new.materials.append(m)
  for i,p in enumerate(new.polygons):p.material_index=int(newmat[i]);p.use_smooth=old.polygons[int(parent[i])].use_smooth;p.select=old.polygons[int(parent[i])].select
  for i,v in enumerate(new.vertices):v.select=old.vertices[i].select if i<N else bool(old.vertices[pa[i-N,0]].select and old.vertices[pa[i-N,1]].select)
  em={tuple(sorted(e.vertices[:])):e for e in old.edges};edgeparent={tuple(sorted((a,N+i))):(a,b)for i,(a,b) in enumerate(mids)};edgeparent.update({tuple(sorted((b,N+i))):(a,b)for i,(a,b) in enumerate(mids)})
  for e in new.edges:
   v=tuple(sorted(e.vertices[:]))
   src=em.get(v) or em.get(edgeparent.get(v,(-1,-1)));e.use_edge_sharp=src.use_edge_sharp if src else False;e.select=src.select if src else False;e.use_seam=src.use_seam if src else False
  for name,(typ,k,prior,full)in attrs.items():
   at=new.attributes.new(name=name,type=typ,domain='POINT')
   for item,v in zip(at.data,full):setattr(item,k,v.item()if np.ndim(v)==0 else tuple(v))
   _,got=attr_values(at);assert np.array_equal(got[:N],prior)
  if old.color_attributes.active_color:new.color_attributes.active_color=new.color_attributes[old.color_attributes.active_color.name]
  o.data=new
  for s,(link,m)in zip(o.material_slots,slots):s.link=link;s.material=m
  assert len(o.vertex_groups)==0
  for name,locked,entries,weights in groups:
   g=o.vertex_groups.new(name=name);g.lock_weight=locked;by=collections.defaultdict(list)
   for i,we in enumerate(weights):
    if we>0:by[float(we)].append(i)
   for we,idx in by.items():g.add(idx,we,'REPLACE')
  o.vertex_groups.active_index=active_group
  for name,v,val,sm,sx,intr,rel,vg,mute in meta:
   k=o.shape_key_add(name=name,from_mix=False);k.data.foreach_set('co',interp(v).astype(np.float32).ravel());k.slider_min=sm;k.slider_max=sx;k.interpolation=intr;k.vertex_group=vg;k.mute=mute;k.value=val
  for name,_,_,_,_,_,rel,_,_ in meta:o.data.shape_keys.key_blocks[name].relative_key=o.data.shape_keys.key_blocks[rel]
  o.data.vertices.foreach_set('co',raw_new.astype(np.float32).ravel());o.data.update();o.active_shape_key_index=active_key;bpy.context.view_layer.update();Knew=o.data.shape_keys.key_blocks;toggle=[]
  for a,b,n,p,expected in states:
   Knew[1].value=a;Knew[2].value=b;Knew[4].value=n;Knew[3].value=p;bpy.context.view_layer.update();q,t,m=native(o);err=float(np.max(np.linalg.norm(q-expected,axis=1)));assert err<1e-7 and np.array_equal(t,TT) and np.array_equal(m,newmat) and np.array_equal(q[:N],expected[:N]);toggle.append({'E24':a,'A':b,'N1':n,'purse':p,'replay_um':err*1e6})
  for name,_,val,*_ in meta:Knew[name].value=val
  bpy.context.view_layer.update();p,t,m=native(o);assert np.array_equal(p[:N],P) and np.array_equal(t,TT) and np.array_equal(m,newmat)
  assert np.array_equal(np.array([tuple(v.co)for v in o.data.vertices])[:N],raw) and all(np.array_equal(np.array([tuple(v.co)for v in Knew[name].data])[:N],v)for name,v,*_ in meta)
  for name,lock,entries,weights in groups:
   g=o.vertex_groups[name];actual=np.zeros(len(V));oldentries=[]
   for v in o.data.vertices:
    for k in v.groups:
     if k.group==g.index:actual[v.index]=k.weight;oldentries.append((v.index,k.weight))if v.index<N else None
   assert oldentries==entries and np.max(np.abs(actual-weights))<1e-7
  actual_tree=tree(p,t);assert not nonincident(actual_tree,t)
  for x in scene.objects:
   if x==o or x.type!='MESH' or not x.name.startswith(prefix+' | '):continue
   q,f,_=native(x);C=tree(q,f);z={tuple(i)for i in contact_pairs.get(x.name,[])};qp={(int(parent[i]),j)for i,j in actual_tree.overlap(C)}
   if z!=qp:raise ValueError(('Native rounded contact parent mismatch',x.name,len(qp-z),len(z-qp)))
  R={'native_fingerprint':fingerprint(P,T,mat),'triangle_parent':parent.tolist(),'new_triangles':TT.tolist(),'new_edges':NE.tolist(),'new_vertex_weights':{str(N+i):[[int(a),.5],[int(b),.5]]for i,(a,b) in enumerate(mids)},'old_to_new_triangles':{str(i):np.where(parent==i)[0].tolist()for i in range(F)},'split_original_triangles':np.flatnonzero(np.bincount(parent,minlength=F)>1).tolist(),'old_boundary_edges':[list(e)for e in boundary],'old_boundary_vertex_ids':sorted({v for e in boundary for v in e}),'host_parent_triangles':sorted(host),'contact_parent_triangles':sorted(contact_parents),'old_contact_pairs':contact_pairs,'face_attachment_counts':attach,'toggle_replay':toggle,'old_raw_keys_attrs_groups_exact':True,'ordered_edges_exact':True,'mapped_external_contacts':contacts,'nonincident_self':0,'linear_area_error':float(max(abs(sums/A-1))),'linear_normal_dot_min':float(min(normal0)),'new_group_weights_interpolated':True,'groom_remap_required':False,'patch_boundary_vertex_ids':sorted({int(v) for e in local_boundary for v in e}),'affected_old_vertex_ids':[int(v) for v in patch_ids]}
  if old.users==0:bpy.data.meshes.remove(old)
  return R
 except:
  if new is not None:
   if o.data==new:o.data=old
   if new.users==0:bpy.data.meshes.remove(new)
  raise
 finally:w.scene=prev
