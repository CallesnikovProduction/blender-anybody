"""Conforming interior nasal relief: boundary-zero slope analytic field sampled on natural vestibular child triangles."""
import bpy,numpy as np,collections,sys
from pathlib import Path
from nasal_geometry import fingerprint
from purse_geometry import native,tree,geometry,nonincident,FACE,KEY as PKEY
from neutral_depth_geometry import KEY as NKEY
KEY='D37 | Rounded shallow vestibule'
def edges(T):
 e=collections.defaultdict(list)
 for i,t in enumerate(T):
  for a,b in zip(t,np.roll(t,-1)):e[tuple(sorted((int(a),int(b))))].append(i)
 return e

def bowl_plan(P,T,M,mp,c,source):
 if isinstance(source,(str,Path)):
  with np.load(source) as f:source={k:f[k] for k in ('face','tri','mat')}
 oldP=np.asarray(source['face']);oldT=np.asarray(source['tri']);oldM=np.asarray(source['mat']);N=len(oldP);F=len(oldT);parent=np.asarray(mp['triangle_parent']);assert mp['native_fingerprint']==fingerprint(oldP,oldT,oldM) and np.array_equal(P[:N],oldP) and np.array_equal(T,np.asarray(mp['new_triangles'])) and np.array_equal(M,oldM[parent]);assert (len(P),len(T))==(1885,3608)
 for v,weights in mp['new_vertex_weights'].items():
  assert np.linalg.norm(P[int(v)]-sum(float(w)*oldP[int(i)]for i,w in weights))<1e-7
 A,G=geometry(oldP,oldT);E=edges(oldT);D=np.zeros_like(P);dat=[];boundary=set();patch=set();rim_edges=[]
 for core in c['cores']:
  oldpatch=set(np.flatnonzero(np.isin(oldT,core).any(1)).tolist());assert len(oldpatch)==14 and not patch&oldpatch;patch|=oldpatch;cp=np.flatnonzero(np.isin(oldT,core).all(1));assert len(cp)==2;ax=-np.average(G[cp],axis=0,weights=A[cp]);ax/=np.linalg.norm(ax);C=oldP[core].mean(0);u=oldP[core[1]]-oldP[core[0]];u-=np.dot(u,ax)*ax;u/=np.linalg.norm(u);v=np.cross(ax,u);p=np.c_[(P-C)@u,(P-C)@v];bd=[e for e,fs in E.items() if len(set(fs)&oldpatch)==1];assert len(bd)==8;rim_edges+=bd;ring=sorted({i for e in bd for i in e});boundary.update(ring);ring=sorted(ring,key=lambda i:np.arctan2(p[i,1],p[i,0]));q=p[ring];de=np.roll(q,-1,axis=0)-q;ni=np.c_[-de[:,1],de[:,0]]/np.linalg.norm(de,axis=1)[:,None];dc=np.sum(-q*ni,axis=1);assert min(dc)>0
  dist=np.sum((p[:,None,:]-q[None,:,:])*ni,axis=2);t=np.clip(dist/(dc[None,:]*c['band_fraction']),0.,1.);g=np.prod(t*t*(3-2*t),axis=1)*np.exp(-c['falloff']*np.sum((p/(.001*c['scale_mm']))**2,axis=1));g=g/(c['shoulder']+(1-c['shoulder'])*g);g[ring]=0.;idx=np.unique(T[np.isin(parent,list(oldpatch))]);D[idx]=.001*c['depth_mm']*g[idx,None]*ax;dat.append(dict(core_parent=cp.tolist(),ring=ring,axis=ax.tolist(),center=C.tolist(),u=u.tolist(),v=v.tolist(),patch_parent=sorted(oldpatch)))
 active=np.linalg.norm(D,axis=1)>1e-12;affected=active[T].any(1);region=np.isin(parent,list(patch));assert len(patch)==28 and not np.any(D[list(boundary)]) and not np.any(affected&~region) and np.all(M[region]==0);assert np.max(np.linalg.norm(D,axis=1))<=.002001
 return D,dat,boundary,rim_edges,region,affected

def apply_bowl(scene,prefix,mp,c,source,selected=1.):
 if isinstance(source,(str,Path)):
  with np.load(source) as f:source={k:f[k] for k in ('face','tri','mat')}
 assert scene.name.startswith('23 |');w=bpy.context.window;prev=w.scene;w.scene=scene;bpy.context.view_layer.update();o=scene.objects[prefix+' | '+FACE];made=None;pk=None
 try:
  assert set(o.users_scene)=={scene} and o.data.users==1 and not o.modifiers and o.data.shape_keys and KEY not in o.data.shape_keys.key_blocks
  K=o.data.shape_keys.key_blocks;pk=K[PKEY];nk=K[NKEY];assert pk.value==0. and nk.value==1.;P,T,M=native(o);D,dat,bd,rim,region,affected=bowl_plan(P,T,M,mp,c,source);active=np.linalg.norm(D,axis=1)>1e-12;parent=np.asarray(mp['triangle_parent']);E=edges(T);eye={v.index for v in o.data.vertices if any(g.weight>0 for g in v.groups)};assert len(eye)==504;lock=bd|eye|set(T[M!=0].ravel())|{v for e,fs in E.items() if len(fs)==1 for v in e};assert not np.any(D[list(lock)])
  host=set();attach={}
  for x in scene.objects:
   if x.type!='CURVES' or not x.name.startswith(prefix+' | '):continue
   ti=np.array([v.value for v in x.data.attributes['d33_attach_triangle'].data]);ow=x.data.attributes.get('d33_attach_owner');fi=np.ones(len(ti),bool)if ow is None else np.array([a.value for a in ow.data])==0;host.update(ti[fi].tolist());hit=int(np.count_nonzero(affected[ti[fi]]));assert not hit;attach[x.name]=[int(fi.sum()),hit]
  assert len(host)==291 and np.array_equal(T[sorted(host)],np.asarray(source['tri'])[sorted(host)]);lock|=set(T[sorted(host)].ravel());assert not np.any(D[list(lock)])
  raw=np.array([tuple(v.co)for v in o.data.vertices]);prior=[(k.name,np.array([tuple(v.co)for v in k.data]),k.value,k.relative_key.name)for k in K];ai=o.active_shape_key_index;B=K[0];local=np.array([tuple(v.co)for v in B.data]);inv=np.array(o.matrix_world.inverted().to_3x3());refs={}
  for x in scene.objects:
   if x!=o and x.type=='MESH' and x.name.startswith(prefix+' | '):
    p,t,_=native(x);refs[x.name]=tree(p,t)
  lip=P[np.unique(T[M!=0])];lo=lip.min(0);hi=lip.max(0);closure=P[np.unique(T[M==2])];cx=float((lo[0]+hi[0])*.5);cz=float(np.median(closure[:,2]));tx=P[c['tip_id'],0];zz=c['tip_profile_z_mm'];dx=c['tip_profile_dx_mm'];samples=[(float(tx+x*.001),float(z*.001))for x in dx for z in np.linspace(zz[0],zz[1],int(zz[2]))];yz=c['profile_yz_grid_mm'];side_samples=[(float(y*.001),float(z*.001))for y in np.linspace(yz[0],yz[1],int(yz[2]))for z in np.linspace(yz[3],yz[4],int(yz[5]))]
  def witness(A):
   roles=[]
   for xx in np.linspace(lo[0],hi[0],81):
    for z in np.linspace(lo[2],hi[2],41):
     h,_,i,_=A.ray_cast((float(xx),-.25,float(z)),(0,1,0),.5);roles.append(-1 if h is None else int(M[i]))
   h,_,i,_=A.ray_cast((cx,-.25,cz),(0,1,0),.5);assert h is not None and M[i]==2 and all(r>=0 for r in roles);center=(float(h.y),int(M[i]));tip=[]
   for x,z in samples:
    h,_,i,_=A.ray_cast((x,-.25,z),(0,1,0),.5);tip.append(None if h is None else (float(h.y),int(M[i])))
   outline=[]
   for sign in (-1,1):
    for y,z in side_samples:
     h,_,i,_=A.ray_cast((.25*sign,y,z),(-sign,0,0),.5);outline.append(h is not None)
   return roles,center,tip,outline
  def nose(A):
   out=[]
   for d in dat:
    ax=np.array(d['axis']);C=np.array(d['center']);u=np.array(d['u']);v=np.array(d['v']);rr=[]
    for x in np.linspace(-.002,.002,9):
     for y in np.linspace(-.002,.002,9):
      h,_,i,_=A.ray_cast((C+x*u+y*v-.040*ax).tolist(),ax.tolist(),.1);assert h is not None and parent[i] in d['core_parent'];rr.append(float(np.dot(np.array(h)-C,ax)*1000))
    out.append(np.array(rr))
   return out
  base={}
  for p in (0.,.5,1.):
   pk.value=p;bpy.context.view_layer.update();Q,U,V=native(o);assert np.array_equal(U,T) and np.array_equal(V,M);X=tree(Q,T);ss=nonincident(X,T);pairs={name:set(X.overlap(obj))for name,obj in refs.items()};assert not any(region[i]for z in pairs.values()for i,j in z)
   for name,z in pairs.items():assert {(int(parent[i]),j)for i,j in z}=={tuple(x)for x in mp['old_contact_pairs'].get(name,[])}
   base[p]=(Q,ss,pairs,witness(X),nose(X),geometry(Q,T))
  pk.value=0.;bpy.context.view_layer.update();assert np.array_equal(native(o)[0],P)
  k=o.shape_key_add(name=KEY,from_mix=False);made=k;k.relative_key=B;k.data.foreach_set('co',(local+D@inv.T).astype(np.float32).ravel());k.slider_min=0.;k.slider_max=1.;results=[]
  relevant=[(e,fs)for e,fs in E.items()if len(fs)==2 and region[fs].any()];assert all(e in E and len(E[e])==2 for e in rim)
  def ang(G,fs):return float(np.degrees(np.arccos(np.clip(G[fs[0]]@G[fs[1]],-1,1))))
  for p in (0.,.5,1.,0.):
   pk.value=p;Q0,ss0,pairs0,w0,r0,(A0,G0)=base[p]
   for val in (0.,.5,1.,0.):
    k.value=val;bpy.context.view_layer.update();Q,U,V=native(o);err=float(np.max(np.linalg.norm(Q-(Q0+val*D),axis=1)));assert err<1e-7 and np.array_equal(U,T) and np.array_equal(V,M) and np.array_equal(Q[~active],Q0[~active]) and np.array_equal(Q[list(lock)],Q0[list(lock)])
    if val==0.:assert np.array_equal(Q,Q0)
    A,G=geometry(Q,T);ratio=A/A0;dot=np.sum(G*G0,axis=1);assert min(ratio[region])>.80 and max(ratio[region])<1.45 and min(dot[region])>.80;ma=max(ang(G,fs)for _,fs in relevant);rg=max(ang(G,E[e])-ang(G0,E[e])for e in rim);ia=max(ang(G,fs)for e,fs in relevant if e not in rim);assert ma<65. and rg<10.
    X=tree(Q,T);ss=nonincident(X,T);assert not ss-ss0;contacts={}
    for name,obj in refs.items():
     z=set(X.overlap(obj));assert z==pairs0[name]
     if z:contacts[name]=len(z)
    assert witness(X)==w0;delta=[]
    for a0,a1 in zip(r0,nose(X)):
     dd=a1-a0;assert min(dd)>.35*val-.01 and np.median(dd)>1.05*val-.01 and max(dd)<2.02*val+.01;delta.append(np.percentile(dd,[0,50,100]).tolist())
    results.append(dict(N1=1.,purse=p,bowl=val,replay_um=err*1e6,area_minmax=[float(min(ratio[region])),float(max(ratio[region]))],normal_dot_min=float(min(dot[region])),max_incident_dihedral_deg=ma,max_internal_dihedral_deg=ia,max_rim_growth_deg=rg,contacts=contacts,self_count=len(ss),closure_hits=3321,tip_profile_exact=True,profile_mask_exact=True,depth_delta_percentiles_mm=delta))
  pk.value=0.;k.value=0.;bpy.context.view_layer.update();assert np.array_equal(native(o)[0],P) and np.array_equal(np.array([tuple(v.co)for v in o.data.vertices]),raw) and all(np.array_equal(np.array([tuple(v.co)for v in K[name].data]),vv)and K[name].value==value and K[name].relative_key.name==rel for name,vv,value,rel in prior)
  o.active_shape_key_index=ai;k.value=selected;bpy.context.view_layer.update();assert nk.value==1. and pk.value==0.
  return dict(key=KEY,selected=selected,affected_vertex_ids=np.flatnonzero(active).tolist(),affected_triangle_ids=np.flatnonzero(affected).tolist(),patch_boundary_vertex_ids=sorted(bd),world_delta_m=D.tolist(),max_delta_mm=float(np.max(np.linalg.norm(D,axis=1))*1000),groom=attach,host_exact=True,old_raw_keys_exact=True,axis_contract=dat,states=results)
 except:
  if pk is not None:pk.value=0.
  if made:o.shape_key_remove(made)
  bpy.context.view_layer.update();raise
 finally:w.scene=prev
