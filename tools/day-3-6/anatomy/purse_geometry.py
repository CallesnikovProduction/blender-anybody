"""Reversible static purse based on native material geometry. No source-specific photo marks, no rig/animation. Default neutral exactly zero."""
import bpy,numpy as np,collections
from mathutils.bvhtree import BVHTree
FACE='FaceFit and folded lid margins';KEY='D36 | Gentle purse • static pose'
def smooth(x):
 x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))
def purse_plan(P,T,mat,c):
 p=P*1000.;lip=set(T[mat==1].ravel());crease=set(T[mat==2].ravel());skin=set(T[mat==0].ravel());outer=lip&skin;inner=lip&crease;a=np.array(sorted(lip|crease));lo=p[a].min(0);hi=p[a].max(0);cx=(lo[0]+hi[0])*.5;rx=(hi[0]-lo[0])*.5;zc=float(np.median(p[list(crease),2]));seam_dead=float(np.max(np.abs(p[list(crease),2]-zc)))+.15
 x,y,z=p.T;xx=x-cx;zz=z-zc;wx=1-smooth((np.abs(xx)-rx)/c['side_margin_mm']);wzlo=smooth((z-(lo[2]-c['lower_margin_mm']))/c['lower_margin_mm']);wzhi=1-smooth((z-hi[2])/c['upper_margin_mm']);wy=1-smooth((y-hi[1])/c['posterior_margin_mm']);w=wx*wzlo*wzhi*wy;central=np.exp(-(xx/(rx*.82))**2);seam_gate=smooth((np.abs(zz)-seam_dead)/c['vertical_transition_mm']);d=np.zeros_like(p)
 d[:,0]=-c['gather_fraction']*xx*w;lower=smooth((-zz-seam_dead)/c['vertical_transition_mm']);d[:,1]=-c['forward_mm']*w*(.55+.45*central)*(1-c['lower_forward_discount']*lower);d[:,2]=-np.where(zz>=0,c['upper_compress'],c['lower_compress'])*zz*w*seam_gate*(.4+.6*central)
 return d/1000.,dict(center_x_mm=float(cx),center_z_mm=float(zc),closure_dead_mm=seam_dead,outer_corner_ids=[int(min(outer,key=lambda i:p[i,0])),int(max(outer,key=lambda i:p[i,0]))],closure_corner_ids=[int(min(inner,key=lambda i:p[i,0])),int(max(inner,key=lambda i:p[i,0]))],lip_vertex_ids=sorted(int(i)for i in lip|crease),crease_vertex_ids=sorted(int(i)for i in crease),outer_border_ids=sorted(int(i)for i in outer))
def native(o):
 e=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=e.to_mesh()
 try:
  m.calc_loop_triangles();P=np.array([tuple(e.matrix_world@v.co)for v in m.vertices]);T=np.array([tuple(t.vertices)for t in m.loop_triangles]);mat=np.array([m.polygons[t.polygon_index].material_index for t in m.loop_triangles]);return P,T,mat
 finally:e.to_mesh_clear()
def geometry(P,T):
 X=P[T];n=np.cross(X[:,1]-X[:,0],X[:,2]-X[:,0]);a=np.linalg.norm(n,axis=1);return a,n/np.maximum(a[:,None],1e-30)
def tree(p,t):return BVHTree.FromPolygons(p.tolist(),t.tolist(),all_triangles=True)
def nonincident(X,T):
 a=[set(t)for t in T];return {(i,j)for i,j in X.overlap(X)if i<j and not a[i]&a[j]}
def apply_purse(scene,prefix,config):
 if not scene.name.startswith('22 |'):raise ValueError('Isolated S22 required')
 w=bpy.context.window;prev=w.scene;w.scene=scene;bpy.context.view_layer.update();o=scene.objects[prefix+' | '+FACE];made=None
 try:
  if set(o.users_scene)!={scene} or o.data.users!=1 or not o.data.shape_keys or KEY in o.data.shape_keys.key_blocks or o.modifiers:raise ValueError('Unexpected/shared face')
  P,T,mat=native(o);D,R=purse_plan(P,T,mat,config);N=len(P);A,n=geometry(P,T);active=np.linalg.norm(D,axis=1)>1e-12;affected=active[T].any(1);eye={v.index for v in o.data.vertices if any(g.weight>0 for g in v.groups)};assert len(eye)==504
  e=collections.defaultdict(list)
  for i,t in enumerate(T):
   for a,b in zip(t,np.roll(t,-1)):e[tuple(sorted((int(a),int(b))))].append(i)
  bd={v for edge,fs in e.items()if len(fs)==1 for v in edge};assert not np.any(D[list(eye|bd)]) and not np.any(D[R['crease_vertex_ids'],2]);assert max(abs(D[:,0]))<=.0041 and max(abs(D[:,1]))<=.003 and max(abs(D[:,2]))<=.0012
  B=o.data.shape_keys.key_blocks[0];base=np.array([tuple(o.matrix_world@v.co)for v in B.data]);assert np.max(np.linalg.norm(base[active]-P[active],axis=1))<1e-7
  att={}
  for x in scene.objects:
   if x.type!='CURVES' or not x.name.startswith(prefix+' | '):continue
   ti=np.array([a.value for a in x.data.attributes['d33_attach_triangle'].data]);ow=x.data.attributes.get('d33_attach_owner');fi=np.ones(len(ti),bool)if ow is None else np.array([a.value for a in ow.data])==0;hit=np.count_nonzero(affected[ti[fi]]);att[x.name]={'face_count':int(fi.sum()),'affected':int(hit)};assert hit==0
  refs={};t0=tree(P,T);self0=nonincident(t0,T)
  for x in scene.objects:
   if x!=o and x.type=='MESH' and x.name.startswith(prefix+' | '):
    p,t,_=native(x);C=tree(p,t);refs[x.name]=(C,set(t0.overlap(C)))
  raw=np.array([tuple(v.co)for v in o.data.vertices]);oldkeys=[(k.name,np.array([tuple(v.co)for v in k.data]),k.value,k.relative_key.name)for k in o.data.shape_keys.key_blocks];active_index=o.active_shape_key_index;key=o.shape_key_add(name=KEY,from_mix=False);made=key;key.relative_key=B;local=np.array([tuple(v.co)for v in B.data]);inv=np.array(o.matrix_world.inverted().to_3x3());key.data.foreach_set('co',(local+D@inv.T).astype(np.float32).ravel());key.slider_min=0.;key.slider_max=1.;results=[]
  lip=P[R['lip_vertex_ids']];lo=lip.min(0);hi=lip.max(0)
  for val in (0.,.5,1.,0.):
   key.value=val;bpy.context.view_layer.update();Q,U,M=native(o);expected=P+val*D;err=float(np.max(np.linalg.norm(Q-expected,axis=1)));assert err<1e-7 and np.array_equal(U,T) and np.array_equal(M,mat) and np.array_equal(Q[~active],P[~active]);
   if val==0.:assert np.array_equal(Q,P)
   ar,n1=geometry(Q,T);ratio=ar[affected]/A[affected];dot=np.sum(n[affected]*n1[affected],axis=1);assert min(ratio)>.55 and max(ratio)<1.6 and min(dot)>.9
   tree1=tree(Q,T);self1=nonincident(tree1,T);assert not self1-self0
   contacts={}
   for name,(C,old)in refs.items():
    new=set(tree1.overlap(C));assert new==old
    if new or old:contacts[name]=[len(old),len(new)]
   hit=0;roles=collections.Counter()
   for xx in np.linspace(lo[0],hi[0],81):
    for zz in np.linspace(lo[2],hi[2],41):
     h,_,i,_=tree1.ray_cast((float(xx),-.25,float(zz)),(0,1,0),.5)
     if h is not None:hit+=1;roles[int(mat[i])]+=1
   h,_,i,_=tree1.ray_cast((R['center_x_mm']/1000,-.25,R['center_z_mm']/1000),(0,1,0),.5);assert h is not None and mat[i] in (1,2) and hit==81*41 and roles[2]>0
   def span(k):return float(np.ptp(Q[R[k],0])*1000)
   results.append({'value':val,'replay_um':err*1e6,'area_ratio_minmax':[float(min(ratio)),float(max(ratio))],'normal_dot_min':float(min(dot)),'outer_span_mm':span('outer_corner_ids'),'closure_span_mm':span('closure_corner_ids'),'center_hit_role':int(mat[i]),'center_first_hit_y_mm':float(h.y*1000),'closure_grid_material_counts':dict(roles),'face_hits':hit,'self_count':len(self1),'contacts':contacts})
  o.active_shape_key_index=active_index;key.value=0.;bpy.context.view_layer.update();assert np.array_equal(np.array([tuple(v.co)for v in o.data.vertices]),raw) and all(np.array_equal(np.array([tuple(v.co)for v in o.data.shape_keys.key_blocks[k].data]),vv)and o.data.shape_keys.key_blocks[k].value==value and o.data.shape_keys.key_blocks[k].relative_key.name==rel for k,vv,value,rel in oldkeys)
  R.update(key=KEY,default=0.,affected_ids=np.flatnonzero(active).tolist(),max_delta_xyz_mm=(np.max(abs(D),axis=0)*1e3).tolist(),states=results,eye_and_boundary_exact=True,groom_attachment=att,config=config);return R
 except:
  if made:o.shape_key_remove(made)
  raise
 finally:w.scene=prev
