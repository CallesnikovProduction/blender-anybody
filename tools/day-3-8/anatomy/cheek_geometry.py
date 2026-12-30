"""Broad native malar/buccal volume study. Continuous C2 depth window, existing topology, no photo fit or width/height edit."""
import bpy,numpy as np,hashlib,collections,sys
from pathlib import Path
for parent in Path(__file__).resolve().parents:
    q=parent/"day-3-6/anatomy"
    if (q/"purse_geometry.py").is_file():sys.path.insert(0,str(q));break
from purse_geometry import native,tree,geometry,nonincident,FACE,KEY as PKEY
from neutral_depth_geometry import KEY as NKEY
KEY='D38 | Malar and cheek continuity'
def fingerprint(P,T,M):
 h=hashlib.sha256();h.update(P.astype('<f8').tobytes());h.update(T.astype('<i8').tobytes());h.update(M.astype('<i8').tobytes());return h.hexdigest()
def smooth(x):
 x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))
def cheek_plan(P,T,M,c):
 assert fingerprint(P,T,M)==c['native_fingerprint'];x,y,z=(P*1000.).T;ax=np.abs(x-x[c['center_id']]);q=c['window'];h=c['volume'];inner=q['inner_x_mm']+q['lower_medial_shift_mm']*smooth((-z-q['lower_medial_start_mm'])/q['lower_medial_band_mm']);wx=smooth((ax-inner)/q['medial_band_mm'])*smooth((q['outer_x_mm']-ax)/q['lateral_band_mm']);wz=smooth((q['upper_z_mm']-z)/q['upper_band_mm'])*smooth((z-q['lower_z_mm'])/q['lower_band_mm']);wy=smooth((-y-q['posterior_gate_mm'])/q['posterior_band_mm']);amp=h['lower_mm']+(h['peak_mm']-h['lower_mm'])*np.exp(-((z-h['center_z_mm'])/h['sigma_z_mm'])**2);dy=-.001*amp*wx*wz*wy;D=np.zeros_like(P);D[:,1]=dy;return D

def apply_cheek(scene,prefix,c,selected=1.):
 if not scene.name.startswith('24 |'):raise ValueError('Isolated S24 required')
 w=bpy.context.window;prev=w.scene;w.scene=scene;bpy.context.view_layer.update();o=scene.objects[prefix+' | '+FACE];made=None;pk=None
 try:
  assert set(o.users_scene)=={scene} and o.data.users==1 and not o.modifiers and o.data.shape_keys and KEY not in o.data.shape_keys.key_blocks
  K=o.data.shape_keys.key_blocks;pk=K[PKEY];nk=K[NKEY];assert pk.value==0. and nk.value==1.;P,T,M=native(o);D=cheek_plan(P,T,M,c);active=np.abs(D[:,1])>1e-12;affected=active[T].any(1);assert active.sum()==c['expected_moved'] and np.all(M[affected]==0) and np.max(np.abs(D[:,1]))<=.004001 and np.array_equal(D[:,[0,2]],np.zeros_like(D[:,[0,2]]));assert not np.any(D[np.abs(P[:,0]-P[c['center_id'],0])<=c['window']['inner_x_mm']*.001]);
  E=collections.defaultdict(list)
  for i,t in enumerate(T):
   for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append(i)
  bd={v for edge,fs in E.items() if len(fs)==1 for v in edge};eye={v.index for v in o.data.vertices if any(g.weight>0 for g in v.groups)};assert len(eye)==504;lock=bd|eye|set(c['protected_ids'])|set(T[M!=0].ravel());assert not np.any(D[list(lock)])
  att={};host=set()
  for x in scene.objects:
   if x.type!='CURVES' or not x.name.startswith(prefix+' | '):continue
   ti=np.array([v.value for v in x.data.attributes['d33_attach_triangle'].data]);ow=x.data.attributes.get('d33_attach_owner');fi=np.ones(len(ti),bool)if ow is None else np.array([a.value for a in ow.data])==0;host.update(ti[fi].tolist());hit=int(np.count_nonzero(affected[ti[fi]]));assert hit==0;att[x.name]=[int(fi.sum()),hit]
  assert len(host)==291;lock.update(T[list(host)].ravel());assert not np.any(D[list(lock)])
  raw=np.array([tuple(v.co)for v in o.data.vertices]);prior=[(k.name,np.array([tuple(v.co)for v in k.data]),k.value,k.relative_key.name)for k in K];ai=o.active_shape_key_index;B=K[0];local=np.array([tuple(v.co)for v in B.data]);inv=np.array(o.matrix_world.inverted().to_3x3());refs={}
  for x in scene.objects:
   if x!=o and x.type=='MESH' and x.name.startswith(prefix+' | '):
    p,t,_=native(x);refs[x.name]=tree(p,t)
  lip=P[np.unique(T[M!=0])];lo=lip.min(0);hi=lip.max(0);closure=P[np.unique(T[M==2])];cx=float((lo[0]+hi[0])*.5);cz=float(np.median(closure[:,2]));tx=P[c['center_id'],0];zz=c['tip_profile_z_mm'];dx=c['tip_profile_dx_mm'];tip_samples=[(float(tx+x*.001),float(z*.001))for x in dx for z in np.linspace(zz[0],zz[1],int(zz[2]))];xz=c['frontal_grid_mm'];grid=[(float(x*.001),float(z*.001))for x in np.linspace(xz[0],xz[1],int(xz[2]))for z in np.linspace(xz[3],xz[4],int(xz[5]))]
  def witness(A):
   def ray(x,z):
    h,_,i,_=A.ray_cast((float(x),-.25,float(z)),(0,1,0),.5);return None if h is None else (float(h.y),int(M[i]))
   roles=[]
   for xx in np.linspace(lo[0],hi[0],81):
    for z in np.linspace(lo[2],hi[2],41):
     q=ray(xx,z);roles.append(-1 if q is None else q[1])
   center=ray(cx,cz);assert center is not None and center[1]==2 and all(r>=0 for r in roles);tip=[ray(x,z)for x,z in tip_samples];front=[]
   for x,z in grid:
    q=ray(x,z);front.append(-1 if q is None else q[1])
   return roles,center,tip,front
  def sections(A):
   vals=[]
   for z in c['section_z_mm']:
    for side in (-1,1):
     Y=[]
     for x in c['section_abs_x_mm']:
      h,_,i,_=A.ray_cast((float(side*x*.001),-.25,float(z*.001)),(0,1,0),.5);Y.append(None if h is None else float(h.y*1000))
     if any(q is None for q in Y):continue
     y=np.array(Y);xx=np.array(c['section_abs_x_mm'],float);ix=int(np.where(xx==c['section_mid_x_mm'])[0][0]);sag=float(np.interp(xx[ix],[xx[0],xx[-1]],[y[0],y[-1]])-y[ix]);vals.append(dict(z=z,side=side,y_mm=Y,sag_mm=sag,min_slope=float(np.min(np.diff(y)/np.diff(xx)))))
   return vals
  def profile(Q):
   X=Q[T];rows=[]
   for z in np.linspace(xz[3]*.001,xz[4]*.001,173):
    pp=[]
    for j in range(3):
     a=X[:,j];b=X[:,(j+1)%3];aa=a[:,2]-z;bb=b[:,2]-z;ix=(aa*bb<=0)&(np.abs(bb-aa)>1e-12);f=-aa[ix]/(bb[ix]-aa[ix]);pp.append(a[ix]+f[:,None]*(b[ix]-a[ix]))
    q=np.concatenate(pp);rows.append([q[:,1].min(),q[:,1].max()])
   return np.array(rows)
  base={}
  for p in (0.,.5,1.):
   pk.value=p;bpy.context.view_layer.update();Q,U,V=native(o);assert np.array_equal(U,T) and np.array_equal(V,M);X=tree(Q,T);ss=nonincident(X,T);pairs={name:set(X.overlap(obj))for name,obj in refs.items()};assert not any(affected[i]for z in pairs.values()for i,j in z);base[p]=(Q,ss,pairs,witness(X),sections(X),profile(Q),geometry(Q,T))
  pk.value=0.;bpy.context.view_layer.update();assert np.array_equal(native(o)[0],P)
  k=o.shape_key_add(name=KEY,from_mix=False);made=k;k.relative_key=B;k.data.foreach_set('co',(local+D@inv.T).astype(np.float32).ravel());k.slider_min=0.;k.slider_max=1.;results=[]
  relevant=[(e,fs)for e,fs in E.items()if len(fs)==2 and affected[fs].any()]
  def ang(G,fs):return float(np.degrees(np.arccos(np.clip(G[fs[0]]@G[fs[1]],-1,1))))
  for p in (0.,.5,1.,0.):
   pk.value=p;Q0,ss0,pairs0,w0,r0,pr0,(A0,G0)=base[p]
   for val in (0.,.5,1.,0.):
    k.value=val;bpy.context.view_layer.update();Q,U,V=native(o);err=float(np.max(np.linalg.norm(Q-(Q0+val*D),axis=1)));assert err<1e-7 and np.array_equal(U,T) and np.array_equal(V,M) and np.array_equal(Q[:,[0,2]],Q0[:,[0,2]]) and np.array_equal(Q[~active],Q0[~active]) and np.array_equal(Q[list(lock)],Q0[list(lock)])
    if val==0.:assert np.array_equal(Q,Q0)
    A,G=geometry(Q,T);ratio=A/A0;dot=np.sum(G*G0,axis=1);assert min(ratio[affected])>.85 and max(ratio[affected])<1.18 and min(dot[affected])>.94;an0=np.array([ang(G0,fs)for _,fs in relevant]);an1=np.array([ang(G,fs)for _,fs in relevant]);assert max(an1-an0)<14. and not np.any((an1>80)&(an0<=80));
    X=tree(Q,T);ss=nonincident(X,T);assert not ss-ss0;contacts={}
    for name,obj in refs.items():
     z=set(X.overlap(obj));assert z==pairs0[name]
     if z:contacts[name]=[len(pairs0[name]),len(z)]
    w1=witness(X);assert w1==w0,('Closure/tip/frontal role raster changed',sum(a!=b for a,b in zip(w1[0],w0[0])),w1[1],w0[1],sum(a!=b for a,b in zip(w1[2],w0[2])),sum(a!=b for a,b in zip(w1[3],w0[3])))
    r1=sections(X);assert len(r1)==len(r0);sections_out=[]
    for a0,a1 in zip(r0,r1):
     assert a0['z']==a1['z'] and a0['side']==a1['side'];gain=a1['sag_mm']-a0['sag_mm'];depth=(np.array(a0['y_mm'])-np.array(a1['y_mm']));
     if a0['z'] in c['primary_section_z_mm']:assert gain>1.15*val-.02 and a1['min_slope']>=-.01
     sections_out.append(dict(z=a1['z'],side=a1['side'],base_y_mm=a0['y_mm'],candidate_y_mm=a1['y_mm'],sag_before_after_mm=[a0['sag_mm'],a1['sag_mm']],max_anterior_delta_mm=float(max(depth)),minimum_candidate_slope=a1['min_slope']))
    pd=float(np.max(abs(profile(Q)-pr0))*1000);assert pd<.005
    results.append(dict(N1=1.,purse=p,cheek=val,replay_um=err*1e6,area_minmax=[float(min(ratio[affected])),float(max(ratio[affected]))],normal_dot_min=float(min(dot[affected])),dihedral_p95_old_new=[float(np.percentile(an0,95)),float(np.percentile(an1,95))],max_dihedral_growth_deg=float(max(an1-an0)),contacts=contacts,self_count=len(ss),closure_hits=3321,tip_profile_exact=True,frontal_role_grid_exact=len(w1[3]),profile_extrema_max_delta_mm=pd,sections=sections_out))
  pk.value=0.;k.value=0.;bpy.context.view_layer.update();assert np.array_equal(native(o)[0],P) and np.array_equal(np.array([tuple(v.co)for v in o.data.vertices]),raw) and all(np.array_equal(np.array([tuple(v.co)for v in K[name].data]),vv)and K[name].value==value and K[name].relative_key.name==rel for name,vv,value,rel in prior)
  o.active_shape_key_index=ai;k.value=selected;bpy.context.view_layer.update();assert nk.value==1. and pk.value==0.
  bands=c['region_bands_z_mm'];labels={str(j):[int(i)for i in np.flatnonzero(affected&(P[T].mean(1)[:,2]*1000>=lo)&(P[T].mean(1)[:,2]*1000<hi))]for j,(lo,hi)in enumerate(bands)}
  return dict(key=KEY,selected=selected,affected_vertex_ids=np.flatnonzero(active).tolist(),affected_triangles=np.flatnonzero(affected).tolist(),locked_vertex_ids=sorted(int(i)for i in lock),region_triangle_ids=labels,region_bands_z_mm=bands,world_delta_m=D.tolist(),max_anterior_delta_mm=float(np.max(np.abs(D[:,1]))*1000),groom=att,host_exact=True,old_raw_keys_exact=True,topology_exact=True,XZ_exact=True,states=results)
 except:
  if pk is not None:pk.value=0.
  if made:o.shape_key_remove(made)
  bpy.context.view_layer.update();raise
 finally:w.scene=prev
