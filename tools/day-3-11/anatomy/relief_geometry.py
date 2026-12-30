"""Bounded native infraorbital relief and exterior nasal shoulder studies. Existing rest topology, no photo fit or optical change."""
import bpy,numpy as np,collections,sys,hashlib,itertools
from pathlib import Path
for p in Path(__file__).resolve().parents:
 q=p/'day-3-6/anatomy'
 if (q/'purse_geometry.py').is_file():sys.path.insert(0,str(q));break
from purse_geometry import native,tree,geometry,nonincident,FACE,KEY as PKEY
from neutral_depth_geometry import KEY as NKEY
KEYS={'under':'D311 | Infraorbital soft support','nose':'D311 | Exterior nasal shoulder continuity'}
def fingerprint(P,T,M):
 h=hashlib.sha256();h.update(P.astype('<f8').tobytes());h.update(T.astype('<i8').tobytes());h.update(M.astype('<i8').tobytes());return h.hexdigest()
def smooth(x):
 x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))
def adjacency(T):
 adj=collections.defaultdict(set);edges=collections.defaultdict(list)
 for j,t in enumerate(T):
  for i in t:adj[int(i)].update(int(a)for a in set(t)-{i})
  for a,b in zip(t,np.roll(t,-1)):edges[tuple(sorted((int(a),int(b))))].append(j)
 return adj,edges
def screened(V,adj,w,target,lam):
 ids=np.flatnonzero(w>1e-10);ix={int(v):i for i,v in enumerate(ids)};A=np.eye(len(ids));rhs=target[ids].copy()
 for j,v in enumerate(ids):
  for u in adj[v]:
   ew=lam/max(1.5,np.linalg.norm(V[v]-V[u]))**2;A[j,j]+=ew
   if u in ix:A[j,ix[u]]-=ew
 return ids,A,rhs
def plan_under(P,T,M,g,lock,adj,edges,c,common):
 V=P*1000.;w=np.zeros(len(V))
 for side in 'RL':
  rim=np.asarray(g[f'E24 {side} | rim']);rr=np.r_[rim[32:],rim[0]];p=V[rr];ix=np.argsort(p[:,0]);xx=p[ix,0];zz=p[ix,2];u=(V[:,0]-xx[0])/(xx[-1]-xx[0]);h=np.interp(V[:,0],xx,zz)-V[:,2];wx=smooth(np.minimum(u,1-u)/c['x_fade']);lo,pk,hi=(c[n]for n in ('h_low_mm','h_peak_mm','h_high_mm'));wf=wx*smooth((h-lo)/(pk-lo))*smooth((hi-h)/(hi-pk))*smooth((-V[:,1]-c['anterior_start_mm'])/c['anterior_band_mm']);wf[(u<=0)|(u>=1)]=0.;w=np.maximum(w,wf)
 w[list(lock)]=0.;ids,A,b=screened(V,adj,w,-c['amp_mm']*w,c['screen_lambda']);d=np.zeros_like(P);d[ids,1]=np.linalg.solve(A,b)*.001
 return d,{'method':'C2 inferior-arc support, fixed eyelids and host triangles, screened connected depth field'}
def basal_samples(c):
 lo,hi,num=c['basal_abs_x_mm'];return [(float(a*.001),float(y*.001),-.08)for a in np.r_[np.linspace(-hi,-lo,num),np.linspace(lo,hi,num)]for y in np.linspace(*c['basal_y_mm'])]
def apply_fields(scene,prefix,config,names):
 if not scene.name.startswith('27 |'):raise ValueError('Isolated S27 required')
 c=config['common'];w=bpy.context.window;prev=w.scene;w.scene=scene;bpy.context.view_layer.update();o=scene.objects[prefix+' | '+FACE];made=[];pk=None;ai=o.active_shape_key_index
 try:
  assert set(o.users_scene)=={scene} and o.data.users==1 and not o.modifiers and o.data.shape_keys
  K=o.data.shape_keys.key_blocks;pk=K[PKEY];nk=K[NKEY];assert nk.value==1. and pk.value==0. and all(KEYS[n]not in K for n in names)
  P,T,M=native(o);assert fingerprint(P,T,M)==c['native_fingerprint'];adj,edges=adjacency(T);bd={i for e,rs in edges.items()if len(rs)==1 for i in e};g={v.name:sorted(p.index for p in o.data.vertices if any(q.group==v.index and q.weight>0 for q in p.groups))for v in o.vertex_groups};eye=set(i for ids in g.values()for i in ids);assert len(eye)==504;host=set();att={}
  for x in scene.objects:
   if x.type!='CURVES' or not x.name.startswith(prefix+' | '):continue
   ti=np.array([v.value for v in x.data.attributes['d33_attach_triangle'].data]);ow=x.data.attributes.get('d33_attach_owner');fi=np.ones(len(ti),bool)if ow is None else np.array([a.value for a in ow.data])==0;host.update(ti[fi].tolist());att[x.name]=ti[fi].tolist()
  H=set(T[list(host)].ravel());assert len(host)==c['expected_host_triangles'] and len(H)==c['expected_host_vertices'];lock=bd|eye|H|set(T[M!=0].ravel());D={};regions={};plans={}
  for n in names:
   if n=='under':d,info=plan_under(P,T,M,g,lock,adj,edges,config[n],c)
   elif n=='nose':
    from nasal_shoulder import plan_nose
    d,info=plan_nose(P,T,M,g,lock,adj,edges,config[n],c)
   else:raise ValueError(n)
   active=np.linalg.norm(d,axis=1)>1e-12;affected=active[T].any(1);assert active.sum()==config[n]['expected_moved'] and affected.sum()==config[n]['expected_affected_tris'] and np.all(M[affected]==0) and not np.any(d[list(lock)]) and not np.any(d[:,[0,2]]) and np.max(abs(d[:,1]))<c['max_delta_mm']*.001001;assert not np.any(affected[list(host)])
   D[n]=d;regions[n]=(active,affected);plans[n]=info
  active=np.logical_or.reduce([regions[n][0]for n in names]);affected=np.logical_or.reduce([regions[n][1]for n in names]);assert sum(int(regions[n][0].sum())for n in names)==int(active.sum())
  old=[(k.name,np.array([tuple(v.co)for v in k.data]),k.value,k.relative_key.name)for k in K];raw=np.array([tuple(v.co)for v in o.data.vertices]);B=K[0];local=old[0][1];inv=np.array(o.matrix_world.inverted().to_3x3());refs={};other={}
  for x in scene.objects:
   if x!=o and x.type=='MESH' and x.name.startswith(prefix+' | '):
    p,t,m=native(x);refs[x.name]=tree(p,t);other[x.name]=fingerprint(p,t,m)
  lip=P[np.unique(T[M!=0])];lo=lip.min(0);hi=lip.max(0);cl=P[np.unique(T[M==2])];cx=float((lo[0]+hi[0])*.5);cz=float(np.median(cl[:,2]));tx=P[c['tip_id'],0];tip=[(float(tx+x*.001),float(z*.001))for x in c['tip_x_offsets_mm']for z in np.linspace(*c['tip_z_mm'])];front=[(float(x*.001),-.25,float(z*.001))for x in np.linspace(*c['front_x_mm'])for z in np.linspace(*c['front_z_mm'])];basal=basal_samples(c)
  def witness(X):
   def ray(x,z):
    h,_,i,_=X.ray_cast((float(x),-.25,float(z)),(0,1,0),.5);return None if h is None else (float(h.y),int(M[i]))
   roles=[-1 if (q:=ray(x,z))is None else q[1]for x in np.linspace(lo[0],hi[0],81)for z in np.linspace(lo[2],hi[2],41)];center=ray(cx,cz);assert center is not None and center[1]==2 and all(r>=0 for r in roles)
   ff=[];bb=[]
   for orig in front:
    h,_,i,_=X.ray_cast(orig,(0,1,0),.5);ff.append(None if h is None else int(i))
   for orig in basal:
    h,_,i,_=X.ray_cast(orig,(0,0,1),.5);bb.append(None if h is None else (int(i),float(h.z)))
   return roles,center,[ray(x,z)for x,z in tip],ff,bb
  def prof(Q):
   X=Q[T];rows=[]
   for z in np.linspace(*c['profile_z_mm'])*.001:
    pp=[]
    for j in range(3):
     a=X[:,j];b=X[:,(j+1)%3];aa=a[:,2]-z;bb=b[:,2]-z;ix=(aa*bb<=0)&(np.abs(bb-aa)>1e-12);f=-aa[ix]/(bb[ix]-aa[ix]);pp.append(a[ix]+f[:,None]*(b[ix]-a[ix]))
    q=np.concatenate(pp);rows.append([q[:,1].min(),q[:,1].max()])
   return np.array(rows)
  base={}
  for p in (0.,.5,1.):
   pk.value=p;bpy.context.view_layer.update();Q,U,V=native(o);assert np.array_equal(U,T) and np.array_equal(V,M);X=tree(Q,T);ss=nonincident(X,T);pairs={n:set(X.overlap(obj))for n,obj in refs.items()};assert not any(affected[i]for z in pairs.values()for i,j in z);base[p]=(Q,ss,pairs,witness(X),prof(Q),geometry(Q,T))
  pk.value=0.;bpy.context.view_layer.update();assert np.array_equal(native(o)[0],P)
  for n in names:
   k=o.shape_key_add(name=KEYS[n],from_mix=False);made.append(k);k.relative_key=B;k.data.foreach_set('co',(local+D[n]@inv.T).astype(np.float32).ravel());k.slider_min=0.;k.slider_max=1.;k.value=0.
  states=[];relevant=np.array([rs for e,rs in edges.items()if len(rs)==2 and affected[rs].any()]);shape_states=[(0.,),(.5,),(1.,),(0.,)]if len(names)==1 else [(0.,0.),(.5,0.),(1.,0.),(0.,.5),(0.,1.),(.5,.5),(1.,.5),(.5,1.),(1.,1.),(0.,0.)]
  def angles(G):return np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',G[relevant[:,0]],G[relevant[:,1]]),-1,1)))
  for p in (0.,.5,1.,0.):
   pk.value=p;Q0,ss0,pairs0,w0,pr0,(A0,G0)=base[p]
   for vals in shape_states:
    for k,v in zip(made,vals):k.value=v
    bpy.context.view_layer.update();Q,U,V=native(o);d=sum((D[n]*v for n,v in zip(names,vals)),np.zeros_like(P));err=float(np.max(np.linalg.norm(Q-Q0-d,axis=1)));assert err<1e-7 and np.array_equal(U,T) and np.array_equal(V,M) and np.array_equal(Q[:,[0,2]],Q0[:,[0,2]]) and np.array_equal(Q[~active],Q0[~active]) and np.array_equal(Q[list(lock)],Q0[list(lock)])
    if max(vals)==0.:assert np.array_equal(Q,Q0)
    A,G=geometry(Q,T);ratio=A/A0;dot=np.sum(G*G0,axis=1);an0=angles(G0);an1=angles(G);assert min(ratio[affected])>.85 and max(ratio[affected])<1.18 and min(dot[affected])>.94 and max(an1-an0)<c['max_dihedral_growth_deg'] and not np.any((an1>80)&(an0<=80));X=tree(Q,T);ss=nonincident(X,T);assert not ss-ss0;contacts={n:set(X.overlap(obj))for n,obj in refs.items()};assert contacts==pairs0;w1=witness(X);assert w1==w0,('frontal/basal/closure/tip first-hit',sum(a!=b for a,b in zip(w1[3],w0[3])),sum(a!=b for a,b in zip(w1[4],w0[4])));pd=float(np.max(abs(prof(Q)-pr0))*1000);assert pd<.005
    states.append(dict(purse=p,field_values=dict(zip(names,vals)),replay_um=err*1e6,area_minmax=[float(min(ratio[affected])),float(max(ratio[affected]))],normal_dot_min=float(min(dot[affected])),dihedral_p95_old_new=[float(np.percentile(an0,95)),float(np.percentile(an1,95))],max_dihedral_growth_deg=float(max(an1-an0)),contact_counts={n:len(z)for n,z in contacts.items()if z},self_count=len(ss),frontal_firsthit_exact=sum(v is not None for v in w1[3]),basal_firsthit_exact=sum(v is not None for v in w1[4]),closure_hits=len(w1[0]),profile_extrema_delta_mm=pd))
  pk.value=0.
  for k in made:k.value=0.
  bpy.context.view_layer.update();assert np.array_equal(native(o)[0],P) and np.array_equal(np.array([tuple(v.co)for v in o.data.vertices]),raw) and all(np.array_equal(np.array([tuple(v.co)for v in K[n].data]),vv)and K[n].value==value and K[n].relative_key.name==rel for n,vv,value,rel in old)
  for x in scene.objects:
   if x.name in other:assert fingerprint(*native(x))==other[x.name]
  o.active_shape_key_index=ai
  for k in made:k.value=1.
  bpy.context.view_layer.update()
  return dict(fields={n:dict(key=KEYS[n],selected=1.,world_delta_m=D[n].tolist(),affected_vertex_ids=np.flatnonzero(regions[n][0]).tolist(),affected_triangles=np.flatnonzero(regions[n][1]).tolist(),plan=plans[n],max_delta_mm=float(np.max(abs(D[n][:,1]))*1000))for n in names},locked_vertex_ids=sorted(int(i)for i in lock),groom_host_rows=sorted(int(i)for i in host),groom_host_count=len(H),old_keys_raw_exact=True,all_other_meshes_exact=True,topology_exact=True,XZ_exact=True,states=states)
 except:
  if pk is not None:pk.value=0.
  for k in reversed(made):o.shape_key_remove(k)
  bpy.context.view_layer.update();raise
 finally:w.scene=prev
def apply_under(scene,prefix,config):return apply_fields(scene,prefix,config,['under'])
def apply_nose(scene,prefix,config):return apply_fields(scene,prefix,config,['nose'])
def apply_combined(scene,prefix,config):return apply_fields(scene,prefix,config,['under','nose'])
