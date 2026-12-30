"""Reversible model-local nasal fold and shallow vestibule relief, no photo fit or material change."""
import bpy,numpy as np,hashlib,collections,sys
from pathlib import Path
for parent in Path(__file__).resolve().parents:
    for p in (parent/'day-3-6/anatomy',parent/'repo/tools/day-3-6/anatomy'):
        if (p/'purse_geometry.py').is_file():sys.path.insert(0,str(p));break
    else:continue
    break
from purse_geometry import native,tree,geometry,nonincident,FACE,KEY as PKEY
from neutral_depth_geometry import KEY as NKEY
KEY='D37 | Nasal vestibule and alar continuity'
def fingerprint(P,T,M):
 h=hashlib.sha256();h.update(P.astype('<f8').tobytes());h.update(T.astype('<i8').tobytes());h.update(M.astype('<i8').tobytes());return h.hexdigest()
def nasal_plan(P,T,M,c):
 assert fingerprint(P,T,M)==c['native_fingerprint'];A,N=geometry(P,T);D=np.zeros_like(P);core=set();dat=[]
 for s in c['sides']:
  F=s['floor'];R=s['rim'];O=s['outer'];L=s['ridge'];H=s['rim_hold'];assert len(set(F+R+O+L+H))==len(F+R+O+L+H)
  faces=np.flatnonzero(np.isin(T,F).all(1));assert len(faces)==2 and np.all(M[faces]==0);assert np.dot(N[faces[0]],N[faces[1]])>.999
  axis=-np.average(N[faces],axis=0,weights=A[faces]);axis/=np.linalg.norm(axis);assert axis[1]>0 and axis[2]>0;rad=axis.copy();rad[0]=0;rad/=np.linalg.norm(rad)
  D[F]=.001*c['depth_mm']*np.array(c['floor_weights'])[:,None]*axis;D[R]=.001*np.array(c['rim_inward_mm'])[:,None]*axis;D[O]=-.001*np.array(c['outer_relief_mm'])[:,None]*rad;D[L,1]=-.001*np.array(c['ridge_forward_mm']);core.update(F)
  C=P[F].mean(0);ex=P[F[1]]-P[F[0]];ex-=np.dot(ex,axis)*axis;ex/=np.linalg.norm(ex);ey=np.cross(axis,ex);dat.append(dict(floor=F,rim=R+H,faces=faces.tolist(),axis=axis.tolist(),center=C.tolist(),u=ex.tolist(),v=ey.tolist()))
 return D,core,dat

def apply_nasal(scene,prefix,c,selected=1.):
 if not scene.name.startswith('23 |'):raise ValueError('Isolated S23 only')
 w=bpy.context.window;prev=w.scene;w.scene=scene;bpy.context.view_layer.update();o=scene.objects[prefix+' | '+FACE];made=None;pk=None
 try:
  assert set(o.users_scene)=={scene} and o.data.users==1 and not o.modifiers and o.data.shape_keys and KEY not in o.data.shape_keys.key_blocks
  K=o.data.shape_keys.key_blocks;pk=K[PKEY];nk=K[NKEY];assert pk.value==0. and nk.value==1.;P,T,M=native(o);D,core,dat=nasal_plan(P,T,M,c);active=np.linalg.norm(D,axis=1)>1e-12;affected=active[T].any(1);inner=np.isin(T,list(core)).any(1);ext=affected&~inner;assert active.sum()==c['expected_moved'] and np.all(M[affected]==0) and np.max(np.linalg.norm(D,axis=1))<=.002001
  E=collections.defaultdict(list)
  for i,t in enumerate(T):
   for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append(i)
  bd={v for edge,fs in E.items() if len(fs)==1 for v in edge};eye={v.index for v in o.data.vertices if any(g.weight>0 for g in v.groups)};assert len(eye)==504;lock=bd|eye|set(c['protected_ids'])|set(T[M!=0].ravel());assert not np.any(D[list(lock)])
  att={};host=set()
  for x in scene.objects:
   if x.type!='CURVES' or not x.name.startswith(prefix+' | '):continue
   ti=np.array([v.value for v in x.data.attributes['d33_attach_triangle'].data]);ow=x.data.attributes.get('d33_attach_owner');fi=np.ones(len(ti),bool)if ow is None else np.array([a.value for a in ow.data])==0;host.update(ti[fi].tolist());hit=int(np.count_nonzero(affected[ti[fi]]));assert hit==0;att[x.name]=[int(fi.sum()),hit]
  assert len(host)==291;lock.update(T[list(host)].ravel());assert not np.any(D[list(lock)])
  raw=np.array([tuple(v.co)for v in o.data.vertices]);old=[(k.name,np.array([tuple(v.co)for v in k.data]),k.value,k.relative_key.name)for k in K];ai=o.active_shape_key_index;B=K[0];local=np.array([tuple(v.co)for v in B.data]);inv=np.array(o.matrix_world.inverted().to_3x3());refs={}
  for x in scene.objects:
   if x!=o and x.type=='MESH' and x.name.startswith(prefix+' | '):
    p,t,_=native(x);refs[x.name]=tree(p,t)
  lip=P[np.unique(T[M!=0])];lo=lip.min(0);hi=lip.max(0);closure=P[np.unique(T[M==2])];cx=float((lo[0]+hi[0])*.5);cz=float(np.median(closure[:,2]));tx=P[c['tip_id'],0];zz=c['tip_profile_z_mm'];dx=c['tip_profile_dx_mm'];samples=[(float(tx+x*.001),float(z*.001))for x in dx for z in np.linspace(zz[0],zz[1],int(zz[2]))]
  yz=c['profile_yz_grid_mm'];side_samples=[(float(y*.001),float(z*.001))for y in np.linspace(yz[0],yz[1],int(yz[2]))for z in np.linspace(yz[3],yz[4],int(yz[5]))]
  def witness(A):
   roles=[]
   for xx in np.linspace(lo[0],hi[0],81):
    for z in np.linspace(lo[2],hi[2],41):
     h,_,i,_=A.ray_cast((float(xx),-.25,float(z)),(0,1,0),.5);roles.append(-1 if h is None else int(M[i]))
   h,_,i,_=A.ray_cast((cx,-.25,cz),(0,1,0),.5);assert h is not None and M[i]==2 and all(r>=0 for r in roles)
   center=(float(h.y),int(M[i]));tip=[]
   for x,z in samples:
    h,_,i,_=A.ray_cast((x,-.25,z),(0,1,0),.5);tip.append(None if h is None else (float(h.y),int(M[i])))
   outline=[]
   for sign in (-1,1):
    for y,z in side_samples:
     h,_,i,_=A.ray_cast((.25*sign,y,z),(-sign,0,0),.5);outline.append(h is not None)
   return roles,center,tip,outline
  def nosewitness(A,Q):
   ans=[]
   for d in dat:
    ax=np.array(d['axis']);C=np.array(d['center']);u=np.array(d['u']);v=np.array(d['v']);rays=[];ids=[]
    for x in np.linspace(-.002,.002,9):
     for y in np.linspace(-.002,.002,9):
      orig=C+x*u+y*v-.040*ax;h,_,i,_=A.ray_cast(orig.tolist(),ax.tolist(),.1);assert h is not None and i in d['faces'];rays.append(float(np.dot(np.array(h)-C,ax)*1000));ids.append(int(i))
    gap=float((np.mean((Q[d['floor']]-C)@ax)-np.median((Q[d['rim']]-C)@ax))*1000);ans.append((np.array(rays),gap,ids))
   return ans
  states0={}
  for p in (0.,.5,1.):
   pk.value=p;bpy.context.view_layer.update();Q,U,V=native(o);assert np.array_equal(U,T) and np.array_equal(V,M);X=tree(Q,T);self_=nonincident(X,T);basepairs={name:set(X.overlap(obj))for name,obj in refs.items()};assert not any(affected[i]for z in basepairs.values() for i,j in z)
   states0[p]=(Q,X,self_,basepairs,witness(X),nosewitness(X,Q),geometry(Q,T))
  pk.value=0.;bpy.context.view_layer.update();assert np.array_equal(native(o)[0],P)
  key=o.shape_key_add(name=KEY,from_mix=False);made=key;key.relative_key=B;key.data.foreach_set('co',(local+D@inv.T).astype(np.float32).ravel());key.slider_min=0.;key.slider_max=1.;results=[]
  relevant=[(edge,fs)for edge,fs in E.items() if len(fs)==2 and affected[fs].any()]
  for p in (0.,.5,1.,0.):
   pk.value=p;Q0,X0,self0,oldpairs,w0,n0,(A0,G0)=states0[p]
   for val in (0.,.5,1.,0.):
    key.value=val;bpy.context.view_layer.update();Q,U,V=native(o);err=float(np.max(np.linalg.norm(Q-(Q0+val*D),axis=1)));assert err<1e-7 and np.array_equal(U,T) and np.array_equal(V,M) and np.array_equal(Q[~active],Q0[~active]);assert np.array_equal(Q[list(lock)],Q0[list(lock)])
    if val==0.:assert np.array_equal(Q,Q0)
    A,G=geometry(Q,T);ratio=A/A0;dot=np.sum(G*G0,axis=1);assert min(ratio[inner])>.80 and max(ratio[inner])<2.05 and min(dot[inner])>.68;assert min(ratio[ext])>.80 and max(ratio[ext])<1.25 and min(dot[ext])>.95
    angles=[float(np.degrees(np.arccos(np.clip(G[fs[0]]@G[fs[1]],-1,1))))for _,fs in relevant];assert max(angles)<80.
    X=tree(Q,T);ss=nonincident(X,T);assert not ss-self0;con={}
    for name,obj in refs.items():
     pairs=set(X.overlap(obj));assert pairs==oldpairs[name]
     if pairs:con[name]=[len(oldpairs[name]),len(pairs)]
    witness1=witness(X);roles0,center0,tip0,outline0=w0;roles1,center1,tip1,outline1=witness1
    assert roles1==roles0 and center1==center0 and tip1==tip0 and outline1==outline0,('closure/central-tip/profile first-hit',sum(a!=b for a,b in zip(roles0,roles1)),center0,center1,sum(a!=b for a,b in zip(tip0,tip1)),sum(a!=b for a,b in zip(outline0,outline1)))
    nr=nosewitness(X,Q);delta=[]
    for (r0,g0,_),(r1,g1,_)in zip(n0,nr):
     dz=r1-r0;assert min(dz)>=(1.25*val-.01) and max(dz)<=(1.91*val+.01);assert .99*val<=(g1-g0+.005)
     delta.append(dict(rays=81,depth_delta_mm=np.percentile(dz,[0,50,100]).tolist(),rim_gap_mm=[g0,g1]))
    results.append(dict(N1=1.,purse=p,nasal=val,replay_um=err*1e6,inner_area_minmax=[float(min(ratio[inner])),float(max(ratio[inner]))],inner_normal_dot=float(min(dot[inner])),exterior_area_minmax=[float(min(ratio[ext])),float(max(ratio[ext]))],exterior_normal_dot=float(min(dot[ext])),max_incident_dihedral_deg=max(angles),self_count=len(ss),contact_pairs=con,closure_hits=len(roles1),closure_role=2,profile_outline_exact=True,tip_profile_exact=True,vestibule=delta))
  pk.value=0.;key.value=0.;bpy.context.view_layer.update();assert np.array_equal(native(o)[0],P) and np.array_equal(np.array([tuple(v.co)for v in o.data.vertices]),raw)
  assert all(np.array_equal(np.array([tuple(v.co)for v in K[k].data]),vv)and K[k].value==value and K[k].relative_key.name==rel for k,vv,value,rel in old)
  o.active_shape_key_index=ai;key.value=selected;bpy.context.view_layer.update();assert nk.value==1. and pk.value==0.
  return dict(key=KEY,selected=selected,affected_ids=np.flatnonzero(active).tolist(),affected_triangles=np.flatnonzero(affected).tolist(),inner_triangles=np.flatnonzero(inner).tolist(),exterior_triangles=np.flatnonzero(ext).tolist(),max_delta_mm=float(np.max(np.linalg.norm(D,axis=1))*1000),world_delta_m=D.tolist(),locked_exact=True,old_raw_keys_exact=True,topology_exact=True,host_triangles=len(host),groom=att,axis_contract=dat,states=results)
 except:
  if pk is not None:pk.value=0.
  if made:o.shape_key_remove(made)
  bpy.context.view_layer.update();raise
 finally:w.scene=prev
