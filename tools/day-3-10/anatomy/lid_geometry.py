"""Small bilateral upper lid aperture, sliding on native anterior shell; protected historic optics and lower lids."""
import bpy,numpy as np,hashlib,collections,sys
from pathlib import Path
for p in Path(__file__).resolve().parents:
    q=p/'day-3-6/anatomy'
    if (q/'purse_geometry.py').is_file():sys.path.insert(0,str(q));break
from purse_geometry import native,tree,geometry,nonincident,FACE,KEY as PKEY
from neutral_depth_geometry import KEY as NKEY
KEY='D310 | Upper lid aperture • selective iris study'
def fingerprint(P,T,M):
 h=hashlib.sha256();h.update(P.astype('<f8').tobytes());h.update(T.astype('<i8').tobytes());h.update(M.astype('<i8').tobytes());return h.hexdigest()
def smooth(x):
 x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))
def front(refs,prefix,side,x,z):
 h=[]
 for role in ('Scleral volume','Corneal shell'):
  hit=refs[prefix+' | '+role+' '+side].ray_cast((float(x),-.15,float(z)),(0,1,0),.3)[0]
  if hit is not None:h.append(float(hit.y))
 if not h:raise ValueError(('No anterior shell at lid site',side,x,z))
 return min(h)
def shell_seating(refs,prefix,side,p):
 x,y,z=p;f=front(refs,prefix,side,x,z);v=[]
 for role in ('Scleral volume','Corneal shell'):
  hit,n,idx,d=refs[prefix+' | '+role+' '+side].find_nearest(tuple(p));v.append((float(d)*1000,float((np.array(p)-np.array(hit))@np.array(n))*1000))
 near=[s for d,s in v if d<.45];return float((y-f)*1000),min(near)if near else None,sorted(v)
def plan_lid(P,T,M,g,refs,prefix,host_lock,c):
 assert fingerprint(P,T,M)==c['native_fingerprint'];E=collections.defaultdict(set);B=collections.defaultdict(list)
 for j,t in enumerate(T):
  for i in t:E[i].update(set(t)-{i})
  for a,b in zip(t,np.roll(t,-1)):B[tuple(sorted((int(a),int(b))))].append(j)
 boundary={i for e,fs in B.items()if len(fs)==1 for i in e};V=P*1000.;D=np.zeros_like(P);allowed={};allupper=set();lower=set();rimids={};correction=[];peak=c['peak_mm'];band=c['outer_band_mm'];common=c['shared_depth_fraction'];lock=set(host_lock)|set(T[M!=0].ravel())
 upper_open=set(g['E24 R | upper_ring2'])|set(g['E24 L | upper_ring2']);lock|=boundary-upper_open
 for side in ('R','L'):
  rim=g[f'E24 {side} | rim'];r1=g[f'E24 {side} | upper_ring1'];r2=g[f'E24 {side} | upper_ring2'];assert len(rim)==64 and len(r1)==len(r2)==31
  low=set(rim[33:])|set(g[f'E24 {side} | lower_ring1'])|set(g[f'E24 {side} | lower_ring2']);ex=set(g[f'E24 {side} | first_exterior']);lowex={i for k in rim[33:]for i in E[k]&ex};can=set(g[f'E24 {side} | canthi']);lower|=low|lowex|can;upper=set(rim[1:32])|set(r1)|set(r2);allupper|=upper;allowed[side]={i for i,t in enumerate(T)if i>=c['folded_triangle_start'] and set(t)&upper};r=np.array(rim[:33]);p=V[r];idx=np.argsort(p[:,0]);xx=p[idx,0];zt=p[idx,2];axis=c['iris_axis_model_mm'][side];w=np.sin(np.linspace(0,np.pi,33))**2*np.exp(-.5*((p[:,0]-axis[0])/(c['sigma_iris_fraction']*axis[1]))**2);w/=w.max();ww=w[idx];h=V[:,2]-np.interp(V[:,0],xx,zt);dom=(V[:,0]>xx[0])&(V[:,0]<xx[-1])&(h>=c['below_rim_tolerance_mm'])&(h<band)&(V[:,1]<c['anterior_y_limit_mm']);dom[list(lock|low|lowex|can)]=False
  ids=np.flatnonzero(dom);dz=peak*np.interp(V[ids,0],xx,ww)*(1-smooth(np.maximum(h[ids],0)/band));D[ids,2]=dz/1000.
  for k in range(1,32):
   for i in (rim[k],r1[k-1],r2[k-1]):D[i,2]=peak*w[k]/1000.
  assert not np.any(D[list(lock|low|lowex|can)])
  sideids=np.flatnonzero((D[:,2]!=0)&((P[:,0]<0)if side=='R'else(P[:,0]>0)))
  for i in sideids:
   x,y,z=P[i];D[i,1]=front(refs,prefix,side,x,z+D[i,2])-front(refs,prefix,side,x,z)
  for k in range(1,32):
   i=r2[k-1];x,y,z=P[i];f0=front(refs,prefix,side,x,z);fh=front(refs,prefix,side,x,z+.5*D[i,2]);off=y-f0
   if off>.000015:
    goal=min(.001*c['mid_contact_goal_mm'],.4*off);halfdepth=y+.5*D[i,1]-fh;extra=max(0.,2*(goal-halfdepth));assert extra<=.001*c['max_support_correction_mm'];D[i,1]+=extra
    if extra>1e-8:correction.append([side,k,int(i),extra*1000])
   for j0 in (rim[k],r1[k-1]):D[j0,1]=(1-common)*D[j0,1]+common*D[i,1]
  rimdy=D[r,1][idx]
  for i in sideids:
   if i in upper:continue
   f=c['outer_shared_fraction']*(1-smooth(max(0.,h[i])/c['outer_shared_band_mm']));D[i,1]=(1-f)*D[i,1]+f*np.interp(V[i,0],xx,rimdy)
  rimids[side]={'rim':rim,'r1':r1,'r2':r2,'loop2':[rim[0]]+r2+[rim[32]]+g[f'E24 {side} | lower_ring2']}
 lock|=lower;assert not np.any(D[list(lock)]) and not np.any(D[:,0]);return D,allowed,rimids,lock,correction

def apply_lid(scene,prefix,c,selected=1.):
 if not scene.name.startswith('26 |'):raise ValueError('Isolated S26 required')
 w=bpy.context.window;prev=w.scene;w.scene=scene;bpy.context.view_layer.update();o=scene.objects[prefix+' | '+FACE];made=None;pk=None
 try:
  assert set(o.users_scene)=={scene} and o.data.users==1 and not o.modifiers and o.data.shape_keys and KEY not in o.data.shape_keys.key_blocks
  K=o.data.shape_keys.key_blocks;pk=K[PKEY];nk=K[NKEY];assert pk.value==0. and nk.value==1.;P,T,M=native(o);groups={v.name:sorted(p.index for p in o.data.vertices if any(q.group==v.index and q.weight>0 for q in p.groups))for v in o.vertex_groups};assert len(groups)==16
  c=dict(c);c['iris_axis_model_mm']={};refs={};baseline_mesh={}
  for x in scene.objects:
   if x!=o and x.type=='MESH' and x.name.startswith(prefix+' | '):
    p,t,m=native(x);refs[x.name]=tree(p,t);baseline_mesh[x.name]=fingerprint(p,t,m)
    if x.name in {prefix+' | Iris diaphragm R',prefix+' | Iris diaphragm L'}:c['iris_axis_model_mm'][x.name[-1]]=[float(p[:,0].mean()*1000),float(np.ptp(p[:,0])*1000)]
  assert set(c['iris_axis_model_mm'])=={'R','L'} and all(v[1]>0 for v in c['iris_axis_model_mm'].values())
  host_lock=set();lash_info={};allhosts={}
  for x in scene.objects:
   if x.type!='CURVES' or not x.name.startswith(prefix+' | '):continue
   ti=np.array([v.value for v in x.data.attributes['d33_attach_triangle'].data]);ow=x.data.attributes.get('d33_attach_owner');fi=np.ones(len(ti),bool)if ow is None else np.array([a.value for a in ow.data])==0;allhosts[x.name]=ti[fi].tolist()
   if 'Lashes' in x.name:
    region=np.array([v.value for v in x.data.attributes['d33_region'].data]);upper=(region==1)&fi;lower=(region==2)&fi;assert upper.sum()==166 and lower.sum()==61;host_lock.update(T[ti[lower]].ravel());lash_info=dict(curves=np.flatnonzero(upper).tolist(),host_triangles=ti[upper].tolist(),lower=ti[lower].tolist())
   else:host_lock.update(T[ti[fi]].ravel())
  D,allowed,rimids,lock,correction=plan_lid(P,T,M,groups,refs,prefix,host_lock,c);active=np.linalg.norm(D,axis=1)>1e-12;affected=active[T].any(1);outer=affected&(np.arange(len(T))<c['folded_triangle_start']);inner=affected&~outer;assert active.sum()==c['expected_moved'] and affected.sum()==c['expected_affected_tris'] and np.all(M[affected]==0) and np.max(np.abs(D[:,2]))<=.001001*c['peak_mm'];assert np.count_nonzero(affected[lash_info['host_triangles']])==166 and not np.any(affected[lash_info['lower']]);
  raw=np.array([tuple(v.co)for v in o.data.vertices]);prior=[(k.name,np.array([tuple(v.co)for v in k.data]),k.value,k.relative_key.name)for k in K];ai=o.active_shape_key_index;B=K[0];local=np.array([tuple(v.co)for v in B.data]);inv=np.array(o.matrix_world.inverted().to_3x3());lip=P[np.unique(T[M!=0])];lo=lip.min(0);hi=lip.max(0);closure=P[np.unique(T[M==2])];cx=float((lo[0]+hi[0])*.5);cz=float(np.median(closure[:,2]));tx=P[c['tip_id'],0];zz=c['tip_profile_z_mm'];dx=c['tip_profile_dx_mm'];tip_samples=[(float(tx+x*.001),float(z*.001))for x in dx for z in np.linspace(zz[0],zz[1],int(zz[2]))]
  def witness(A):
   def ray(x,z):
    h,_,i,_=A.ray_cast((float(x),-.25,float(z)),(0,1,0),.5);return None if h is None else (float(h.y),int(M[i]))
   roles=[]
   for xx in np.linspace(lo[0],hi[0],81):
    for z in np.linspace(lo[2],hi[2],41):
     q=ray(xx,z);roles.append(-1 if q is None else q[1])
   center=ray(cx,cz);assert center is not None and center[1]==2 and all(r>=0 for r in roles);return roles,center,[ray(x,z)for x,z in tip_samples]
  def seating(Q):
   out={}
   for side,dd in rimids.items():
    q=Q[dd['loop2']][:,[0,2]]*1000.;area=float(abs(np.sum(q[:,0]*np.roll(q[:,1],-1)-q[:,1]*np.roll(q[:,0],-1)))/2)
    out[side]={'area':area,'rim':[shell_seating(refs,prefix,side,Q[i])for i in dd['rim'][1:32]],'r1':[shell_seating(refs,prefix,side,Q[i])for i in dd['r1']],'r2':[shell_seating(refs,prefix,side,Q[i])for i in dd['r2']]}
   return out
  base={}
  for p in (0.,.5,1.):
   pk.value=p;bpy.context.view_layer.update();Q,U,V=native(o);assert np.array_equal(U,T) and np.array_equal(V,M);X=tree(Q,T);ss=nonincident(X,T);pairs={name:set(X.overlap(obj))for name,obj in refs.items()};base[p]=(Q,ss,pairs,witness(X),seating(Q),geometry(Q,T))
  pk.value=0.;bpy.context.view_layer.update();assert np.array_equal(native(o)[0],P)
  k=o.shape_key_add(name=KEY,from_mix=False);made=k;k.relative_key=B;k.data.foreach_set('co',(local+D@inv.T).astype(np.float32).ravel());k.slider_min=0.;k.slider_max=1.;results=[]
  for p in (0.,.5,1.,0.):
   pk.value=p;Q0,ss0,pairs0,w0,r0,(A0,G0)=base[p]
   for val in (0.,.5,1.,0.):
    k.value=val;bpy.context.view_layer.update();Q,U,V=native(o);err=float(np.max(np.linalg.norm(Q-(Q0+val*D),axis=1)));assert err<1e-7 and np.array_equal(U,T) and np.array_equal(V,M) and np.array_equal(Q[:,0],Q0[:,0]) and np.array_equal(Q[~active],Q0[~active]) and np.array_equal(Q[list(lock)],Q0[list(lock)])
    if val==0.:assert np.array_equal(Q,Q0)
    A,G=geometry(Q,T);ratio=A/A0;dot=np.sum(G*G0,axis=1);assert min(ratio[outer])>.84 and max(ratio[outer])<1.22 and min(dot[outer])>.96 and min(ratio[inner])>.88 and max(ratio[inner])<1.30 and min(dot[inner])>.96
    X=tree(Q,T);ss=nonincident(X,T);assert not ss-ss0;contacts={}
    for name,obj in refs.items():
     z=set(X.overlap(obj));old=pairs0[name];add=z-old;lost=old-z
     if 'Scleral volume' in name or 'Corneal shell' in name:
      side=name[-1];assert all(i in allowed[side] and affected[i]for i,j in add|lost);assert len({i for i,j in add}-{i for i,j in old})<=2
     else:assert z==old
     if z or old:contacts[name]={'old':len(old),'new':len(z),'added':len(add),'lost':len(lost),'new_face_parents':sorted({i for i,j in add}-{i for i,j in old})}
    assert witness(X)==w0;rr=seating(Q);seats={}
    for side in 'RL':
     old=r0[side];new=rr[side];gain=new['area']/old['area']-1;assert gain>=c['ring_area_gain_min']*val-.002 and gain<=c['ring_area_gain_max']*val+.002;stats={}
     for ty in ('rim','r1','r2'):
      dd=[];near=[]
      for oldsite,newsite in zip(old[ty],new[ty]):
       a0,s0,_=oldsite;a1,s1,_=newsite;dd.append(a1-a0);near.append(s1);assert abs(a1-a0)<(.115 if ty=='r2'else .22)
       if ty=='r2' and a0>.015:assert a1>=min(.020,.35*a0)-.002 and (s0 is None or s0>=-.010 or(s1 is not None and s1<=.002))
       if ty=='rim' and a0<-.010:assert a1<.005
      stats[ty]={'max_front_depth_change_mm':float(max(abs(np.array(dd)))),'union_near_signed_minmax_mm':[float(min(v for v in near if v is not None)),float(max(v for v in near if v is not None))]}
     seats[side]={'area_before_after_mm2':[old['area'],new['area']],'gain':gain,'sites':stats}
    results.append(dict(N1=1.,purse=p,lid=val,replay_um=err*1e6,outer_area_minmax=[float(min(ratio[outer])),float(max(ratio[outer]))],inner_area_minmax=[float(min(ratio[inner])),float(max(ratio[inner]))],normal_dot_min=float(min(dot[affected])),contacts=contacts,self_count=len(ss),closure_hits=3321,tip_profile_exact=True,seating=seats))
  pk.value=0.;k.value=0.;bpy.context.view_layer.update();assert np.array_equal(native(o)[0],P) and np.array_equal(np.array([tuple(v.co)for v in o.data.vertices]),raw) and all(np.array_equal(np.array([tuple(v.co)for v in K[name].data]),vv)and K[name].value==value and K[name].relative_key.name==rel for name,vv,value,rel in prior)
  for x in scene.objects:
   if x.name in baseline_mesh:assert fingerprint(*native(x))==baseline_mesh[x.name]
  o.active_shape_key_index=ai;k.value=selected;bpy.context.view_layer.update();assert nk.value==1. and pk.value==0.;Q=native(o)[0];ht=np.array(lash_info['host_triangles'],int)
  return dict(key=KEY,selected=selected,affected_vertex_ids=np.flatnonzero(active).tolist(),affected_triangles=np.flatnonzero(affected).tolist(),locked_vertex_ids=sorted(int(i)for i in lock),allowed_contact_face_ids={s:sorted(int(i)for i in v)for s,v in allowed.items()},world_delta_m=D.tolist(),support_corrections=correction,upper_lash_curve_ids=lash_info['curves'],upper_lash_host_triangles=ht.tolist(),upper_lash_ordered_vertices=T[ht].tolist(),upper_lash_host_prior_m=P[T[ht]].tolist(),upper_lash_host_selected_m=Q[T[ht]].tolist(),old_raw_keys_exact=True,topology_exact=True,optical_surfaces_exact=True,lower_and_canthi_exact=True,states=results)
 except:
  if pk is not None:pk.value=0.
  if made:o.shape_key_remove(made)
  bpy.context.view_layer.update();raise
 finally:w.scene=prev
