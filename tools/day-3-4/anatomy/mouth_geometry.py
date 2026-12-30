"""D34 localized native lip roll. Input is a model-space delta plan produced
from the source mesh alone; no private image marks or subject measurements.
Preserves the native material interfaces and geometry outside the inner fan.
"""
import bpy,numpy as np,hashlib,collections
from mathutils.bvhtree import BVHTree
FACE='FaceFit and folded lid margins';SUPPORT='Cranial vault and cervical support';KEY='D34 | Lip wet-closure roll'
def native(o):
 e=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=e.to_mesh()
 try:
  m.calc_loop_triangles();P=np.array([list(e.matrix_world@v.co) for v in m.vertices]);T=np.array([tuple(t.vertices) for t in m.loop_triangles]);mat=np.array([m.polygons[t.polygon_index].material_index for t in m.loop_triangles]);L=np.array([tuple(n.vector) for n in m.corner_normals]);return P,T,mat,L
 finally:e.to_mesh_clear()
def tree(p,t):return BVHTree.FromPolygons(p.tolist(),t.tolist(),all_triangles=True)
def nonincident(X,T):
 a=[set(t) for t in T];return {(i,j) for i,j in X.overlap(X) if i<j and not a[i]&a[j]}
def edges(T):
 out=collections.defaultdict(list)
 for i,t in enumerate(T):
  for a,b in zip(t,np.roll(t,-1)):out[tuple(sorted((int(a),int(b))))].append(i)
 return out
def area_normal(P,T):
 X=P[T];N=np.cross(X[:,1]-X[:,0],X[:,2]-X[:,0]);A=np.linalg.norm(N,axis=1);return A,N/np.maximum(A[:,None],1e-30)
def edge_angles(P,T,E):
 _,N=area_normal(P,T);return np.degrees(np.arccos(np.clip(np.sum(N[E[:,0]]*N[E[:,1]],axis=1),-1,1)))
def fingerprint(p,T,mat):
 h=hashlib.sha256();h.update(p.astype('<f8').tobytes());h.update(T.astype('<i8').tobytes());h.update(mat.astype('<i8').tobytes());return h.hexdigest()
def validate(scene,prefix,o,M,Q,ids,config):
 P,T,mat,_=M;d=Q-P;Act=np.zeros(len(P),bool);Act[ids]=True;active=Act[T].any(1);E=edges(T);pairs=[(e,p) for e,p in E.items() if len(p)==2];pairids=np.array([p for e,p in pairs]);tag=np.array([sorted(mat[p].tolist())==[1,2] for e,p in pairs]);outertag=np.array([sorted(mat[p].tolist())==[0,1] for e,p in pairs]);lcl=np.array([any(v in set(ids) for v in T[p].ravel()) for e,p in pairs])
 before=edge_angles(P,T,pairids);after=edge_angles(Q,T,pairids);A,N=area_normal(P,T);B,U=area_normal(Q,T);ratio=B[active]/A[active];nd=np.sum(N[active]*U[active],axis=1)
 a,b=tree(P,T),tree(Q,T);old,new=nonincident(a,T),nonincident(b,T);static={};contact_moved=0.;errors=[]
 for x in scene.objects:
  if x==o or x.type!='MESH' or not x.name.startswith(prefix+' | '):continue
  q,t,*_=native(x);C=tree(q,t);i,j=set(a.overlap(C)),set(b.overlap(C))
  if i or j:static[x.name]=[len(i),len(j),len(j-i),len(i-j)]
  if i:contact_moved=max(contact_moved,float(np.max(np.linalg.norm(d[np.unique(T[[k for k,l in i]].ravel())],axis=1))))
  if i!=j:errors.append('changed external contact '+x.name)
 if contact_moved>1e-10:errors.append('existing contact vertices moved')
 if new-old:errors.append('new nonincident self intersection')
 if ratio.min()<config['min_area_ratio'] or ratio.max()>config['max_area_ratio'] or nd.min()<config['min_normal_dot']:errors.append('triangle quality')
 grow=float(np.max((after-before)[lcl&~tag]));p95=lambda a:float(np.percentile(a,95))
 if grow>config['max_local_angle_growth_deg']:errors.append('new local corner regression')
 if p95(after[tag])>=p95(before[tag])-config['minimum_crease_gain_deg']:errors.append('crease gain inadequate')
 # Native first-hit continuity at dense projected closure grid; no added holes.
 m=[set(T[mat==i].ravel()) for i in [0,1,2]];r=sorted(m[1]&m[2]);reg=P[r][:,[0,2]];lo=reg.min(0);hi=reg.max(0);hitn=[0,0];yerr=[];miss=0;kind={}
 for x in np.linspace(lo[0],hi[0],121):
  for z in np.linspace(lo[1],hi[1],33):
   h0,_,i0,_=a.ray_cast((float(x),-.2,float(z)),(0,1,0),.4);h1,_,i1,_=b.ray_cast((float(x),-.2,float(z)),(0,1,0),.4)
   hitn[0]+=h0 is not None;hitn[1]+=h1 is not None
   if (h0 is None)!=(h1 is None):miss+=1
   if h0 is not None and h1 is not None:
    yerr.append(abs(h1.y-h0.y)*1e3);k=f'{mat[i0]}->{mat[i1]}';kind[k]=kind.get(k,0)+1
 if miss or any(k.split('->')[0]!=k.split('->')[1] and v>1 for k,v in kind.items()):errors.append('changed closure projection')
 return {'errors':errors,'actual_affected_vertices':int(np.count_nonzero(np.linalg.norm(d,axis=1)>1e-7)),'planned_vertices':len(ids),'max_delta_mm':float(np.linalg.norm(d,axis=1).max()*1e3),'max_xz_delta_mm':float(np.linalg.norm(d[:,[0,2]],axis=1).max()*1e3),'area_ratio_min':float(ratio.min()),'area_ratio_max':float(ratio.max()),'min_triangle_normal_dot':float(nd.min()),'self_overlap_before':len(old),'self_overlap_after':len(new),'new_self_overlap':len(new-old),'lost_self_overlap':len(old-new),'static_contacts':static,'max_static_contact_delta_mm':contact_moved*1e3,'crease_before_deg':np.percentile(before[tag],[0,50,95,100]).tolist(),'crease_after_deg':np.percentile(after[tag],[0,50,95,100]).tolist(),'outer_boundary_before_deg':np.percentile(before[outertag],[0,50,95,100]).tolist(),'outer_boundary_after_deg':np.percentile(after[outertag],[0,50,95,100]).tolist(),'max_local_angle_growth_deg':grow,'closure_grid':{'n':121*33,'hit_before_after':hitn,'miss_changed':miss,'material_transition_counts':kind,'max_depth_delta_mm':float(max(yerr))}}
def apply_face(scene,prefix='D34',config=None):
 if config is None or not scene.name.startswith('20 |'):raise ValueError('Controlled isolated scene and model-only config required')
 w=bpy.context.window;prev=w.scene;w.scene=scene;bpy.context.view_layer.update();o=scene.objects[prefix+' | '+FACE];made=None
 try:
  if set(o.users_scene)!={scene} or o.data.users!=1 or not o.data.shape_keys or KEY in o.data.shape_keys.key_blocks:raise ValueError('Shared/already edited or missing native key')
  M=native(o);P,T,mat,L=M
  if fingerprint(P,T,mat)!=config['native_fingerprint']:raise ValueError('Unexpected evaluated native mesh')
  ids=np.asarray(config['vertex_ids'],int);dy=np.asarray(config['delta_world_y_m'],float);assert len(ids)==len(dy)==len(set(ids)) and np.isfinite(dy).all() and np.max(np.abs(dy))<=config['cap_m']
  m=[set(T[mat==i].ravel()) for i in [0,1,2]];outer=m[0]&m[1];crease=m[1]&m[2];ends={min(crease,key=lambda i:P[i,0]),max(crease,key=lambda i:P[i,0])};eye={v.index for v in o.data.vertices if any(g.weight>0 for g in v.groups)};assert len(outer)==20 and len(crease)==40 and len(eye)==504
  adj=collections.defaultdict(set)
  for (a,b) in edges(T):adj[a].add(b);adj[b].add(a)
  permitted=(m[2]|{j for i in crease for j in adj[i] if j in m[1]})-outer-ends-eye
  if not set(ids)<=permitted:raise ValueError('Protected or out-of-scope vertex')
  Q=P.copy();Q[ids,1]+=dy
  # Protect both inherited active keys by moving only a region where Basis
  # already equals evaluated anatomy. No other key or native raw mesh touched.
  B=o.data.shape_keys.key_blocks[0];base=np.array([list(o.matrix_world@v.co) for v in B.data]);assert np.max(np.linalg.norm(P[ids]-base[ids],axis=1))<1e-7
  r=validate(scene,prefix,o,M,Q,ids,config)
  if r['errors']:raise ValueError(r)
  key=o.shape_key_add(name=KEY,from_mix=False);made=key;key.relative_key=B;local=np.array([tuple(v.co) for v in B.data]);world_delta=Q-P;inv=np.array(o.matrix_world.inverted().to_3x3());key.data.foreach_set('co',(local+world_delta@inv.T).astype(np.float32).ravel());key.slider_min=0.;key.slider_max=1.;key.value=1.
  bpy.context.view_layer.update();actual=native(o);err=float(np.max(np.linalg.norm(actual[0]-Q,axis=1)));r['native_replay_um']=err*1e6;r['protected_vertices_exact']=bool(np.array_equal(P[np.setdiff1d(np.arange(len(P)),ids)],actual[0][np.setdiff1d(np.arange(len(P)),ids)]));r['old_key_count']=len(o.data.shape_keys.key_blocks)-1
  if err>1e-7 or not r['protected_vertices_exact']:raise ValueError(r)
  # The old custom corner-normal encoding is retained. Measure actual changes,
  # including protected loops outside triangles incident to the modified fan.
  moved=np.isin(T,ids).any(1);loop_active=np.array([moved[p.index] for p in o.data.polygons for _ in p.loop_indices]);A=L;C=actual[3];dot=np.sum(A*C,axis=1)/(np.maximum(np.linalg.norm(A,axis=1)*np.linalg.norm(C,axis=1),1e-30));an=np.degrees(np.arccos(np.clip(dot,-1,1)));r['native_loop_normal_change_deg']={'p95_all':float(np.percentile(an,95)),'max_all':float(max(an)),'p95_outside_incident':float(np.percentile(an[~loop_active],95)),'max_outside_incident':float(max(an[~loop_active]))}
  # Only local vertex fans can cause normal changes. No topology change.
  if r['native_loop_normal_change_deg']['p95_outside_incident']>.10 or r['native_loop_normal_change_deg']['max_outside_incident']>10.:raise ValueError(r)
  return r
 except:
  if made:o.shape_key_remove(made)
  raise
 finally:w.scene=prev
