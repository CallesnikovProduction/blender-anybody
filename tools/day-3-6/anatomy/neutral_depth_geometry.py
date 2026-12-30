"""Native existing-connectivity broad neutral depth alternative, reversible key. No source-specific photo marks."""
import bpy,numpy as np,hashlib,collections
from purse_geometry import native,tree,geometry,nonincident,FACE
KEY='D36 | Neutral tissue continuity'
def fingerprint(P,T,M):
 h=hashlib.sha256();h.update(P.astype('<f8').tobytes());h.update(T.astype('<i8').tobytes());h.update(M.astype('<i8').tobytes());return h.hexdigest()
def apply_neutral(scene,prefix,plan,selected=1.):
 if not scene.name.startswith('22 |'):raise ValueError('Isolated S22 required')
 w=bpy.context.window;prev=w.scene;w.scene=scene;bpy.context.view_layer.update();o=scene.objects[prefix+' | '+FACE];made=None
 try:
  if set(o.users_scene)!={scene} or o.data.users!=1 or not o.data.shape_keys or KEY in o.data.shape_keys.key_blocks or o.modifiers:raise ValueError('Unexpected/shared face')
  P,T,mat=native(o);N=len(P);assert fingerprint(P,T,mat)==plan['native_fingerprint'];dy=np.array(plan['delta_world_y_m'],float);assert len(dy)==N and np.isfinite(dy).all() and max(abs(dy))<=.00156
  D=np.zeros_like(P);D[:,1]=dy;active=abs(dy)>1e-12;affected=active[T].any(1);lock=set(plan['locked_vertex_ids']);eye={v.index for v in o.data.vertices if any(g.weight>0 for g in v.groups)};assert len(eye)==504 and not np.any(D[list(lock|eye)])
  E=collections.defaultdict(list)
  for i,t in enumerate(T):
   for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append(i)
  bd={v for e,fs in E.items()if len(fs)==1 for v in e};crease=set(T[mat==2].ravel());anchors=set(plan['config']['nose_anchor_ids'])|set(plan['config']['lip_anchor_ids']);assert not np.any(D[list(bd|crease|anchors)])
  att={}
  for x in scene.objects:
   if x.type!='CURVES' or not x.name.startswith(prefix+' | '):continue
   ti=np.array([v.value for v in x.data.attributes['d33_attach_triangle'].data]);ow=x.data.attributes.get('d33_attach_owner');fi=np.ones(len(ti),bool)if ow is None else np.array([a.value for a in ow.data])==0;hit=int(np.count_nonzero(affected[ti[fi]]));att[x.name]={'face_count':int(fi.sum()),'affected':hit};assert hit==0
  A,n=geometry(P,T);t0=tree(P,T);self0=nonincident(t0,T);refs={}
  for x in scene.objects:
   if x!=o and x.type=='MESH' and x.name.startswith(prefix+' | '):
    p,t,_=native(x);C=tree(p,t);z=set(t0.overlap(C));refs[x.name]=(C,z);assert not any(affected[i]for i,j in z)
  tipx=P[plan['config']['nose_anchor_ids'][1],0];samples=[(float(tipx+dx),float(z))for dx in (-.003,0.,.003)for z in np.linspace(-.013,.009,41)]
  def tips(A):
   r=[]
   for x,z in samples:
    h,_,i,_=A.ray_cast((x,-.25,z),(0,1,0),.5);r.append(None if h is None else (float(h.y),int(mat[i])))
   return r
  base_tip=tips(t0)
  lo=P[active].min(0);hi=P[active].max(0)
  def frontal(A):
   ids=[];dep=[]
   for xx in np.linspace(lo[0],hi[0],111):
    for zz in np.linspace(lo[2],hi[2],91):
     h,_,i,_=A.ray_cast((float(xx),-.25,float(zz)),(0,1,0),.5);ids.append(-1 if h is None else int(mat[i]));dep.append(np.nan if h is None else float(h.y))
   return np.array(ids),np.array(dep)
  role0,dep0=frontal(t0)
  B=o.data.shape_keys.key_blocks[0];base=np.array([tuple(o.matrix_world@v.co)for v in B.data]);assert np.max(np.linalg.norm(base[active]-P[active],axis=1))<1e-7
  raw=np.array([tuple(v.co)for v in o.data.vertices]);oldkeys=[(k.name,np.array([tuple(v.co)for v in k.data]),k.value,k.relative_key.name)for k in o.data.shape_keys.key_blocks];active_index=o.active_shape_key_index;k=o.shape_key_add(name=KEY,from_mix=False);made=k;k.relative_key=B;local=np.array([tuple(v.co)for v in B.data]);inv=np.array(o.matrix_world.inverted().to_3x3());k.data.foreach_set('co',(local+D@inv.T).astype(np.float32).ravel());k.slider_min=0.;k.slider_max=1.;results=[]
  for val in (0.,.5,1.,0.):
   k.value=val;bpy.context.view_layer.update();Q,U,M=native(o);expected=P+val*D;err=float(np.max(np.linalg.norm(Q-expected,axis=1)));assert err<1e-7 and np.array_equal(U,T) and np.array_equal(M,mat) and np.array_equal(Q[:,[0,2]],P[:,[0,2]]) and np.array_equal(Q[~active],P[~active]);
   if val==0.:assert np.array_equal(Q,P)
   ar,n1=geometry(Q,T);ratio=ar[affected]/A[affected];dot=np.sum(n[affected]*n1[affected],axis=1);assert min(ratio)>.65 and max(ratio)<1.4 and min(dot)>.86
   C=tree(Q,T);self1=nonincident(C,T);assert not self1-self0
   con={}
   for name,(other,old)in refs.items():
    new=set(C.overlap(other));assert new==old
    if old or new:con[name]=[len(old),len(new)]
   role,dep=frontal(C);miss=int(np.count_nonzero((role==-1)!=(role0==-1)));trans=int(np.count_nonzero(role!=role0));valid=(role>=0)&(role0>=0);td=tips(C);tip_miss=sum((a is None)!=(b is None)for a,b in zip(base_tip,td));tip_depth=max([abs(a[0]-b[0])*1000 for a,b in zip(base_tip,td)if a is not None and b is not None] or [0.]);tip_roles=sum(a[1]!=b[1] for a,b in zip(base_tip,td)if a is not None and b is not None)
   if miss or trans>2 or tip_miss or tip_roles or tip_depth>.04:raise ValueError(('Material/outline first-hit',miss,trans,tip_miss,tip_roles,tip_depth))
   results.append({'value':val,'replay_um':err*1e6,'area_ratio_minmax':[float(min(ratio)),float(max(ratio))],'normal_dot_min':float(min(dot)),'static_contacts':con,'self_nonincident':len(self1),'frontal_grid_n':len(role),'frontal_holes_changed':miss,'frontal_material_role_changes':trans,'max_frontal_depth_delta_mm':float(np.max(abs(dep[valid]-dep0[valid]))*1000),'central_nose_profile_ray_count':len(samples),'nose_profile_miss_changed':tip_miss,'nose_profile_role_changes':tip_roles,'max_nose_profile_depth_delta_mm':tip_depth})
  o.active_shape_key_index=active_index;k.value=0.;bpy.context.view_layer.update();assert np.array_equal(np.array([tuple(v.co)for v in o.data.vertices]),raw) and all(np.array_equal(np.array([tuple(v.co)for v in o.data.shape_keys.key_blocks[n].data]),vv)and o.data.shape_keys.key_blocks[n].value==value and o.data.shape_keys.key_blocks[n].relative_key.name==rel for n,vv,value,rel in oldkeys)
  k.value=selected;bpy.context.view_layer.update();return {'key':KEY,'selected_value':selected,'affected_vertex_count':int(active.sum()),'affected_triangle_count':int(affected.sum()),'max_delta_y_mm':float(np.max(abs(dy))*1000),'locked_vertices_exact':True,'XZ_exact':True,'old_raw_keys_exact':True,'groom_attachment':att,'states':results,'plan_metrics':{k:v for k,v in plan.items()if k in ('witness_dihedral_deg','max_delta_mm','area_ratio_minmax','normal_dot_min','perioral','alar','lip')}}
 except:
  if made:o.shape_key_remove(made)
  raise
 finally:w.scene=prev
