"""Native dual-carrier topology-only control with explicit old-parent provenance.
Linear geometry and key/attribute prolongation, no sculpting or material changes.
The existing support custom field is prolonged, never used to fake a cure.
"""
from __future__ import annotations
import bpy,numpy as np,itertools,collections,hashlib,json,sys
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
sys.path.insert(0,str(Path(__file__).resolve().parent))
from adaptive_refine import F,S,plan,edges,geom
ROLES=(F,S)
def native(o,normals=False):
 e=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=e.to_mesh()
 try:
  m.calc_loop_triangles();T=np.asarray([tuple(t.vertices)for t in m.loop_triangles]);assert len(T)==len(m.polygons)and np.array_equal(T,np.asarray([tuple(p.vertices)for p in m.polygons]));P=np.asarray([tuple(e.matrix_world@v.co)for v in m.vertices]);M=np.asarray([p.material_index for p in m.polygons]);n=np.asarray([tuple(v.vector)for v in m.corner_normals]).reshape(-1,3,3)if normals else None;return P,T,M,n
 finally:e.to_mesh_clear()
def fingerprint(a):
 h=hashlib.sha256()
 for v,d in zip(a[:3],('<f8','<i8','<i8')):h.update(v.astype(d).tobytes())
 return h.hexdigest()
def tree(a):return BVHTree.FromPolygons(a[0].tolist(),a[1].tolist(),all_triangles=True)
def nonincident(X,T):
 v=[set(t)for t in T];return {(int(i),int(j))for i,j in X.overlap(X)if i<j and not v[i]&v[j]}
def attrvals(a):
 k={'FLOAT':'value','FLOAT_VECTOR':'vector','BYTE_COLOR':'color','FLOAT_COLOR':'color','INT':'value','BOOLEAN':'value','FLOAT2':'vector'}[a.data_type];return k,np.asarray([getattr(d,k)if k=='value'else tuple(getattr(d,k))for d in a.data])
def normalized(A):return A/np.maximum(np.linalg.norm(A,axis=-1)[...,None],1e-20)
def interp(a,mids):return np.concatenate((a,a[mids].mean(1)),axis=0)
def maxang(a,b):
 dot=np.sum(normalized(a)*normalized(b),axis=-1);return np.rad2deg(np.arccos(np.clip(dot,-1,1)))
def contact_state(roles,refs,parent=None):
 X={r:tree(a)for r,a in roles.items()};pairs={};selfs={}
 for r in ROLES:
  ss=nonincident(X[r],roles[r][1]);selfs[r]=ss
  for k,v in refs.items():
   z=set(X[r].overlap(v));pairs[r,k]=z if parent is None else {(int(parent[r][i]),j)for i,j in z}
 z=set(X[F].overlap(X[S]));pairs[F,S]=z if parent is None else {(int(parent[F][i]),int(parent[S][j]))for i,j in z}
 return X,pairs,selfs

def witnesses(roles,X,c):
 p,t,m,_=roles[F];l=p[np.unique(t[m!=0])];lo=l.min(0);hi=l.max(0);cl=p[np.unique(t[m==2])];cx=float((lo[0]+hi[0])/2);cz=float(np.median(cl[:,2]));tx=p[c['witness_tip_id'],0]
 o=[(float(x),-.25,float(z))for x in np.linspace(lo[0],hi[0],81)for z in np.linspace(lo[2],hi[2],41)];o.append((cx,-.25,cz));o.extend((float(tx+dx),-.25,float(z))for dx in (-.003,0,.003)for z in np.linspace(-.02,.02,41))
 out=[]
 for v in o:
  q,_,i,_=X[F].ray_cast(v,(0,1,0),.5);out.append(None if q is None else (float(q.y),int(m[i]),int(i)))
 assert out[3321] is not None and out[3321][1]==2 and all(q is not None for q in out[:3321]);return out

def witness_equal(wa,wb,par,tol):
 for a,b in zip(wa,wb):
  if a is None or b is None:assert a==b;continue
  assert a[1]==b[1] and abs(a[0]-b[0])<tol and a[2]==int(par[b[2]]),(a,b,'witness drift')

def mesh_build(o,r,pdata,oldnative,config):
 old=o.data;N=len(old.vertices);T=oldnative[1];M=oldnative[2];parent=pdata['parent'];mids=pdata['mids'];TT=pdata['T'];B=pdata['bary'];FM=len(T);assert old.users==1 and old.shape_keys and old.shape_keys.use_relative and not old.shape_keys.animation_data and not o.modifiers
 raw=np.asarray([tuple(v.co)for v in old.vertices]);rn=interp(raw,mids);slots=[(s.link,s.material)for s in o.material_slots];mats=list(old.materials);K=old.shape_keys.key_blocks;km=[(k.name,np.asarray([tuple(v.co)for v in k.data]),float(k.value),k.slider_min,k.slider_max,k.interpolation,k.relative_key.name,k.vertex_group,k.mute)for k in K];assert all(not x[7] for x in km)
 active=o.active_shape_key_index;ag=o.vertex_groups.active_index;groups=[]
 for g in o.vertex_groups:
  w=np.zeros(N);old_entries=[]
  for v in old.vertices:
   for a in v.groups:
    if a.group==g.index:w[v.index]=a.weight;old_entries.append((v.index,a.weight))
  groups.append((g.name,g.lock_weight,old_entries,interp(w,mids)))
 attrs={};uv={};normal0=np.asarray([tuple(v.vector)for v in old.corner_normals]).reshape(-1,3,3);assert bool(old.has_custom_normals)==(r==S)
 for a in old.attributes:
  if a.name.startswith('.') or a.name in ('position','material_index','sharp_face','sharp_edge') or a.name in old.uv_layers:continue
  k,v=attrvals(a)
  if a.domain=='POINT':
   if a.data_type in ('INT','BOOLEAN'):assert np.array_equal(v[mids[:,0]],v[mids[:,1]])
   full=interp(v,mids)
  elif a.domain=='FACE':full=v[parent]
  elif a.domain=='CORNER':
   v0=v.reshape((FM,3)+v.shape[1:]);full=np.einsum('ijk,ik...->ij...',B,v0[parent]).reshape((-1,)+v.shape[1:]);assert a.data_type not in ('INT','BOOLEAN') or np.allclose(full,np.rint(full))
  else:raise ValueError('Unsupported custom attribute '+a.name)
  attrs[a.name]=(a.data_type,a.domain,k,v,full)
 for u in old.uv_layers:
  v=np.asarray([tuple(q.uv)for q in u.data]).reshape(FM,3,2);uv[u.name]=(np.einsum('ijk,ikl->ijl',B,v[parent]).reshape(-1,2),u.active_render)
 req=np.asarray(config.get('edge_order',{}).get(r,pdata['edge_order']),int);want={tuple(sorted(a))for a in pdata['edge_order']};assert len(req)==len(want)and {tuple(sorted(a))for a in req}==want
 # Frozen cross-edition replay: populate valid edges AND the actual corner
 # edge indices explicitly. from_pydata may hash-reorder computed edges even
 # with an explicit input graph; do not ask Blender to recalculate them.
 if r in config.get('edge_order',{}):
  new=bpy.data.meshes.new(old.name+' • adaptive linear paired children')
  lut={tuple(sorted(e)):i for i,e in enumerate(req.tolist())};corner_edges=np.asarray([lut[tuple(sorted((int(a),int(b))))]for t in TT for a,b in zip(t,np.roll(t,-1))],np.int32)
  new.vertices.add(len(rn));new.vertices.foreach_set('co',rn.astype(np.float32).ravel());new.edges.add(len(req));new.edges.foreach_set('vertices',req.astype(np.int32).ravel());new.loops.add(TT.size);new.loops.foreach_set('vertex_index',TT.astype(np.int32).ravel());new.loops.foreach_set('edge_index',corner_edges);new.polygons.add(len(TT));new.polygons.foreach_set('loop_start',3*np.arange(len(TT),dtype=np.int32));new.update(calc_edges=False,calc_edges_loose=True);assert not new.validate(verbose=False,clean_customdata=False),'Explicit frozen graph needed validation repair';new.calc_loop_triangles()
  ne=np.asarray([tuple(e.vertices)for e in new.edges],int);assert np.array_equal(ne,req)and np.array_equal(np.asarray([tuple(t.vertices)for t in new.loop_triangles]),TT)and np.array_equal(np.asarray([l.vertex_index for l in new.loops]),TT.ravel())and np.array_equal(np.asarray([l.edge_index for l in new.loops]),corner_edges)
 else:
  new=bpy.data.meshes.new(old.name+' • adaptive linear paired children');new.from_pydata(rn.tolist(),req.tolist(),TT.tolist());new.update();ne=np.asarray([tuple(e.vertices)for e in new.edges],int);assert len(ne)==len(want)and {tuple(sorted(a))for a in ne}==want
  bpy.data.meshes.remove(new);new=bpy.data.meshes.new(old.name+' • adaptive linear paired children');new.from_pydata(rn.tolist(),ne.tolist(),TT.tolist());new.update();assert np.array_equal(np.asarray([tuple(e.vertices)for e in new.edges],int),ne)
 for prop in old.keys():new[prop]=old[prop]
 for m in mats:new.materials.append(m)
 assert np.array_equal(np.asarray([tuple(p.vertices)for p in new.polygons]),TT)
 for i,p in enumerate(new.polygons):src=old.polygons[parent[i]];p.material_index=int(M[parent[i]]);p.use_smooth=src.use_smooth;p.select=src.select
 for i,v in enumerate(new.vertices):v.select=old.vertices[i].select if i<N else bool(old.vertices[mids[i-N,0]].select and old.vertices[mids[i-N,1]].select)
 em={tuple(sorted(e.vertices[:])):e for e in old.edges};ep={tuple(sorted((int(v),N+i))):tuple(e)for i,e in enumerate(mids)for v in e}
 for e in new.edges:
  v=tuple(sorted(e.vertices[:]));src=em.get(v) or em.get(ep.get(v,(-1,-1)));e.use_edge_sharp=src.use_edge_sharp if src else False;e.select=src.select if src else False;e.use_seam=src.use_seam if src else False
 for name,(typ,domain,k,prior,full)in attrs.items():
  at=new.attributes.new(name=name,type=typ,domain=domain)
  for item,v in zip(at.data,full):setattr(item,k,v.item()if np.ndim(v)==0 else tuple(v))
  _,got=attrvals(at)
  if domain=='POINT':assert np.array_equal(got[:N],prior)
  else:assert len(got)==len(full)
  assert np.max(abs(got.astype(float)-full))<(.009 if typ=='BYTE_COLOR'else 1e-6),(name,'attribute interpolation')
 for name,(a,active_render)in uv.items():
  u=new.uv_layers.new(name=name);u.data.foreach_set('uv',a.astype(np.float32).ravel());u.active_render=active_render
 if old.color_attributes.active_color:new.color_attributes.active_color=new.color_attributes[old.color_attributes.active_color.name]
 if r==S:
  # Existing source custom normals only, affine parent chart prolongation.
  # NOT a new geometric smoothing/cosmetic assignment.
  expected=normalized(np.einsum('ijk,ikl->ijl',B,normal0[parent]));new.normals_split_custom_set(expected.reshape(-1,3).tolist());new.update()
 o.data=new
 for s,(link,m)in zip(o.material_slots,slots):s.link=link;s.material=m
 o.vertex_groups.clear()
 for name,lock,entries,weights in groups:
  g=o.vertex_groups.new(name=name);g.lock_weight=lock;by=collections.defaultdict(list)
  for i,w in enumerate(weights):
   if w>0:by[float(w)].append(i)
  for w,ids in by.items():g.add(ids,w,'REPLACE')
 o.vertex_groups.active_index=ag
 for name,v,val,mi,ma,ip,rel,vg,mute in km:
  k=o.shape_key_add(name=name,from_mix=False);k.data.foreach_set('co',interp(v,mids).astype(np.float32).ravel());k.slider_min=mi;k.slider_max=ma;k.interpolation=ip;k.vertex_group=vg;k.mute=mute;k.value=val
 for name,_,_,_,_,_,rel,_,_ in km:o.data.shape_keys.key_blocks[name].relative_key=o.data.shape_keys.key_blocks[rel]
 o.data.vertices.foreach_set('co',rn.astype(np.float32).ravel());o.data.update();o.active_shape_key_index=active;bpy.context.view_layer.update()
 assert np.array_equal(np.asarray([tuple(v.co)for v in o.data.vertices])[:N],raw)
 for name,v,*_ in km:assert np.array_equal(np.asarray([tuple(q.co)for q in o.data.shape_keys.key_blocks[name].data])[:N],v)
 for name,lock,entries,w in groups:
  g=o.vertex_groups[name];aa=np.zeros(len(rn));ee=[]
  for v in o.data.vertices:
   for a in v.groups:
    if a.group==g.index:aa[v.index]=a.weight;ee.append((v.index,a.weight))if v.index<N else None
  assert ee==entries and np.max(abs(aa-w))<1e-7
 assert bool(o.data.has_custom_normals)==(r==S)
 return old,new,ne

def apply_refinement(scene,prefix,config):
 c=config;assert scene.name.startswith('29 |');w=bpy.context.window;prev=w.scene;w.scene=scene;bpy.context.view_layer.update();objs={r:scene.objects[prefix+' | '+r]for r in ROLES};changed=[]
 try:
  for o in objs.values():assert set(o.users_scene)=={scene} and o.data.users==1 and np.array_equal(np.asarray(o.matrix_world),np.eye(4))
  fn=objs[F].data.shape_keys.key_blocks;sn=objs[S].data.shape_keys.key_blocks;nkey=c['key_names']['N1'];pkey=c['key_names']['purse'];assert fn[nkey].value==1. and fn[pkey].value==0.
  modes=[(n,p)for n,p in itertools.product((0.,.5,1.),repeat=2)];refs={};others={}
  for o in scene.objects:
   if o.type=='MESH' and o not in objs.values()and o.name.startswith(prefix+' | '):others[o.name]=native(o);refs[o.name]=tree(others[o.name])
  base={};contact_union={r:set()for r in ROLES}
  for n,p in modes:
   fn[nkey].value=n;fn[pkey].value=p;bpy.context.view_layer.update();b={r:native(o,True)for r,o in objs.items()};X,pairs,selfs=contact_state(b,refs);assert all(not a for a in selfs.values());base[n,p]=(b,pairs,witnesses(b,X,c))
   for (r,k),z in pairs.items():contact_union[r].update(i for i,j in z);contact_union[k].update(j for i,j in z)if k in ROLES else None
  fn[nkey].value=1.;fn[pkey].value=0.;bpy.context.view_layer.update();prior=base[1.,0.][0]
  A={r+s:v for r,b in prior.items()for s,v in zip(('_v','_t','_m'),b[:3])};locks={r:set(c['locked_parent_ids'][r])for r in ROLES};hosts={r:set()for r in ROLES}
  for o in scene.objects:
   if o.type!='CURVES' or not o.name.startswith(prefix+' | '):continue
   a=o.data.attributes;ti=np.asarray([v.value for v in a['d33_attach_triangle'].data]);ow=a.get('d33_attach_owner');ff=np.ones(len(ti),bool)if ow is None else np.asarray([v.value for v in ow.data])==0;hosts[F].update(ti[ff].tolist());hosts[S].update(ti[~ff].tolist())
  for r in ROLES:assert fingerprint(prior[r])==c['native_fingerprints'][r] and contact_union[r]|hosts[r]<=locks[r],(r,'contact/host lock union incomplete',sorted((contact_union[r]|hosts[r])-locks[r]))
  P,seam,paired=plan(A,c,locks);parent={r:P[r]['parent']for r in ROLES}
  for r in ROLES:
   q=P[r];assert [len(q['P']),len(q['T']),len(q['mids']),len(q['split'])]==c['expected_counts'][r];assert np.array_equal(q['T'][sorted(hosts[r])],prior[r][1][sorted(hosts[r])])
  # Before authoring native meshes, exact parent-mapped BVH physical gate on
  # float32-roundtrip conceptual linear children. No coincidence relaxation.
  for n,p in modes:
   old,z,ww=base[n,p];concept={r:(interp(old[r][0],P[r]['mids']).astype(np.float32).astype(float),P[r]['T'],old[r][2][parent[r]],None)for r in ROLES};_,qp,selfs=contact_state(concept,refs,parent);assert not any(selfs.values()),('T0 conceptual self',n,p,{r:len(v)for r,v in selfs.items()});assert z==qp,('T0 conceptual mapped contact pair drift',n,p,[(str(k),sorted(qp[k]-v)[:10],sorted(v-qp[k])[:10])for k,v in z.items()if v!=qp[k]])
  print('D42_T0_CONCEPTUAL_PASS',flush=True)
  native_edges={}
  for r in ROLES:
   old,new,ne=mesh_build(objs[r],r,P[r],prior[r],c);changed.append((r,old,new));native_edges[r]=ne
  fn=objs[F].data.shape_keys.key_blocks;sn=objs[S].data.shape_keys.key_blocks;rr=[];seam=np.asarray(seam,int)
  for n,p in modes:
   fn[nkey].value=n;fn[pkey].value=p;bpy.context.view_layer.update();old,z,ww=base[n,p];got={r:native(o,True)for r,o in objs.items()};stats={}
   for r in ROLES:
    a=got[r];b=old[r];exp=interp(b[0],P[r]['mids']);err=float(np.max(np.linalg.norm(a[0]-exp,axis=1)));assert err<c['max_replay_m'] and np.array_equal(a[0][:len(b[0])],b[0]) and np.array_equal(a[1],P[r]['T']) and np.array_equal(a[2],b[2][parent[r]])
    aa,nn=geom(a[0],a[1]);bb,mm=geom(b[0],b[1]);ar=np.bincount(parent[r],weights=aa,minlength=len(bb))/bb;dot=np.einsum('ij,ij->i',nn,mm[parent[r]]);assert min(aa)>1e-14 and max(abs(ar-1))<2e-5 and min(dot)>.99999
    expN=normalized(np.einsum('ijk,ikl->ijl',P[r]['bary'],b[3][parent[r]]));ang=maxang(a[3],expN);stats[r]={'replay_nm':err*1e9,'area_parent_error':float(max(abs(ar-1))),'normal_dot_min':float(min(dot)),'corner_normal_angle_p50_p95_p99_max_deg':np.percentile(ang,[50,95,99,100]).tolist()}
    # Inherited support field prolongation only; face normals remain native
    # smooth, their real change is recorded rather than concealed.
    if r==S:assert np.percentile(ang,99)<=c['normal_interpolation_p99_deg'] and max(ang.ravel())<=c['normal_interpolation_max_deg'],('inherited custom normal interpolation drift',stats[r])
   X,qp,selfs=contact_state(got,refs,parent);assert not any(selfs.values()) and z==qp,('T0 actual mapped contact pair drift',n,p,[(str(k),sorted(qp[k]-v)[:10],sorted(v-qp[k])[:10])for k,v in z.items()if v!=qp[k]])
   witness_equal(ww,witnesses(got,X,c),parent[F],c['max_replay_m']);sg=float(np.max(np.linalg.norm(got[F][0][seam[:,0]]-got[S][0][seam[:,1]],axis=1)));assert sg<c['max_seam_gap_m'];rr.append({'N1':n,'purse':p,'stats':stats,'seam_gap_nm':sg*1e9,'contacts':{str(k):len(v)for k,v in qp.items()if v},'witnesses':3445})
  fn[nkey].value=1.;fn[pkey].value=0.;bpy.context.view_layer.update();maps={}
  for r in ROLES:
   q=P[r];T=prior[r][1];N=len(prior[r][0]);cnt=np.bincount(q['parent'],minlength=len(T));split=q['split'];maps[r]={'old_triangle_rows':T.tolist(),'new_triangles':q['T'].tolist(),'triangle_parent':q['parent'].tolist(),'old_to_new_triangles':{str(i):np.flatnonzero(q['parent']==i).tolist()for i in range(len(T))},'new_vertex_weights':{str(N+i):[[int(a),.5],[int(b),.5]]for i,(a,b)in enumerate(q['mids'])},'new_loop_parent_weights':q['bary'].tolist(),'actual_edges':native_edges[r].tolist(),'split_original_triangles':split.tolist(),'affected_old_vertex_ids':np.unique(T[split]).tolist(),'host_parent_triangles':sorted(hosts[r]),'locked_parent_triangles':sorted(locks[r]),'mat_role':prior[r][2][q['parent']].tolist(),'quality_old_new':q['quality_old_new'],'old_count':[N,len(T)],'new_count':[len(q['P']),len(q['T'])],'boundary_old_new':[q['boundary_old'],q['boundary_new']]}
  for o in scene.objects:
   if o.name in others:assert fingerprint(native(o))==fingerprint(others[o.name])
  R={'maps':maps,'seam_old_new_pairs':seam.tolist(),'shared_seam_split_edges':paired,'states':rr,'old_hosts_unsplit_and_exact':True,'old_raw_key_arrays_and_attrs_exact':True,'linear_reference_geometry':True,'no_new_custom_normals':True,'prior_support_custom_normal_field_prolonged':True,'groom_remap_required':False,'all_other_meshes_exact':True}
  for r,old,new in changed:
   if old.users==0:bpy.data.meshes.remove(old)
  return R
 except:
  for r,old,new in reversed(changed):
   if objs[r].data==new:objs[r].data=old
   if new.users==0:bpy.data.meshes.remove(new)
  raise
 finally:w.scene=prev
