"""Read-only Blender QA for exact material transfer to a piecewise-linear remesh.

CLI:
  blender -b SOURCE --disable-autoexec -t 2 --python-exit-code 1 --python SCRIPT -- freeze --out REPORT
  blender -b CANDIDATE --disable-autoexec -t 2 --python-exit-code 1 --python SCRIPT -- verify --baseline REPORT --map MAP --out REPORT

MAP {"roles": {"FaceFit and folded lid margins": {
  "vertex_weights": [[ [source_vid,weight], ...], ...],
  "triangle_parent": [source_tri_id, ...],
  "new_key": optional name, "world_delta_m": optional [[x,y,z],...]
}}}
Vertex weights may also be an append-only dict "new_vertex_weights".
Triangle parent per child; CORNER barycentrics are derived on the specific parent,
never across a UV seam. Unlisted roles require exact native mesh identity.
No material/geometry data are edited or saved. Pose values temporarily toggled then restored.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import bpy
import numpy as np
from mathutils.kdtree import KDTree

AIDX=28; BIDX=29; AP='D41 | '; BP='D42 | '
NKEY='D36 | Neutral tissue continuity'; PKEY='D36 | Gentle purse • static pose'
FACE='FaceFit and folded lid margins'; SUPPORT='Cranial vault and cervical support'
FIELDS=('SkinRest','LipD','UpperD','LowerD','LinerD','LinerT')
def scene(i):return next(s for s in bpy.data.scenes if s.name.startswith(f'{i:02d} |'))
def switch(s):
 bpy.context.window.scene=s
 bpy.context.window.view_layer=s.view_layers['Daylight | dressed study']
 bpy.context.view_layer.update()
 return bpy.context.evaluated_depsgraph_get()
def js(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,default=str)
def h(x):return hashlib.sha256(js(x).encode()).hexdigest()
def bh(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def v(v):
 if isinstance(v,bpy.types.ID):return [v.bl_rna.identifier,v.name]
 if v is None or isinstance(v,(str,bool,int,float)):return v
 try:return [v_ for v_ in v]
 except TypeError:return type(v).__name__
IGN={'rna_type','location','location_absolute','select','width','height','dimensions','parent','show_options','show_preview','show_texture','hide','use_custom_color','color','color_tag','description','bl_description','bl_label','bl_icon','bl_idname','bl_static_type','bl_width_default','bl_width_min','bl_width_max','bl_height_default','bl_height_min','bl_height_max','bl_rna','internal_links','inputs','outputs','node_tree','color_ramp','interface','nodes','links','id_data','index','users','is_updated','is_updated_data','session_uid','is_runtime_data','use_fake_user','use_extra_user','tag','is_embedded_data','is_evaluated','is_missing','is_library_indirect','is_editable','name_full','original','is_linked'}
def rna(x):
 d={}
 for p in x.bl_rna.properties:
  k=p.identifier
  if k in IGN or p.type not in ('BOOLEAN','INT','FLOAT','STRING','ENUM'):continue
  try:d[k]=v(getattr(x,k))
  except:pass
 return d
def socket(s):return [s.identifier,s.name,s.bl_idname,v(getattr(s,'default_value',None)),rna(s)]
def graph(t,cache=None):
 if t is None:return None
 if cache is None:cache={}
 if t.as_pointer() in cache:return cache[t.as_pointer()]
 nodes={}
 for n in t.nodes:
  z={'type':n.bl_idname,'settings':rna(n),'inputs':[socket(q)for q in n.inputs],'outputs':[socket(q)for q in n.outputs]}
  if hasattr(n,'color_ramp'):z['ramp']=[rna(n.color_ramp),[[e.position,list(e.color)]for e in n.color_ramp.elements]]
  if n.type=='GROUP':z['group']=graph(n.node_tree,cache)
  if n.type=='TEX_IMAGE':z['image']=None if n.image is None else [n.image.name,n.image.filepath]
  if n.type=='TEX_COORD':z['object']=None if n.object is None else n.object.name
  if n.type=='RGB_CURVE':z['curves']=[[(tuple(p.location),p.handle_type)for p in c.points]for c in n.mapping.curves]
  nodes[n.name]=z
 d={'name':t.name,'nodes':nodes,'links':sorted([l.from_node.name,l.from_socket.identifier,l.to_node.name,l.to_socket.identifier]for l in t.links),'interface':[(x.name,x.item_type,getattr(x,'in_out',None),getattr(x,'socket_type',None),v(getattr(x,'default_value',None)))for x in t.interface.items_tree]}
 cache[t.as_pointer()]=h(d);return cache[t.as_pointer()]
def mat(m,c):return None if m is None else [m.name,h({'settings':rna(m),'diffuse':list(m.diffuse_color),'graph':graph(m.node_tree,c)})]
def mats(o,c):return {'object':[(s.link,mat(s.material,c))for s in o.material_slots],'mesh':[mat(m,c)for m in o.data.materials]}
def propseq(s,k,n,dtype=np.float32):
 a=np.empty(len(s)*n,dtype=dtype);s.foreach_get(k,a);return a.reshape((-1,n)) if n>1 else a
def coords(m):return propseq(m.vertices,'co',3)
def keycoords(k):return propseq(k.data,'co',3)
def tri(m):
 assert all(p.loop_total==3 for p in m.polygons)
 return propseq(m.loops,'vertex_index',1,np.int32).reshape((-1,3))
def role(o,p):
 assert o.name.startswith(p);return o.name[len(p):]
def attr(a):
 k,n,dtype={'FLOAT':('value',1,np.float32),'FLOAT_VECTOR':('vector',3,np.float32),'FLOAT_COLOR':('color',4,np.float32),'BYTE_COLOR':('color_srgb',4,np.float32),'FLOAT2':('vector',2,np.float32),'INT':('value',1,np.int32),'BOOLEAN':('value',1,np.bool_),'INT8':('value',1,np.int32),'INT32_2D':('value',2,np.int32)}[a.data_type]
 q=propseq(a.data,k,n,dtype);return q
def userattrs(m):return {a.name:a for a in m.attributes if not a.is_internal and a.name!='position' and not a.name.startswith('.')}
def group_array(o):
 g=np.zeros((len(o.data.vertices),len(o.vertex_groups)),np.float32)
 for y in o.data.vertices:
  for q in y.groups:g[y.index,q.group]=q.weight
 return [z.name for z in o.vertex_groups],g
def vis(o):return [getattr(o,k)for k in ('hide_render','hide_viewport','visible_camera','visible_diffuse','visible_glossy','visible_transmission','visible_volume_scatter','visible_shadow','is_holdout','is_shadow_catcher')]
def norm(m):return propseq(m.corner_normals,'vector',3)
def sig(o,c):
 m=o.data;gn,g=group_array(o);keys=m.shape_keys
 return {'raw':bh(coords(m)),'tri':bh(tri(m)),'attrs':{k:[a.data_type,a.domain,bh(attr(a))] for k,a in userattrs(m).items()},'norm':bh(norm(m)),'custom_normals':m.has_custom_normals,'groups':[gn,bh(g)],'slots':mats(o,c),'uv_names':list(m.uv_layers.keys()),'matrix':h([list(x)for x in o.matrix_world]),'vis':vis(o),'smooth':bh(propseq(m.polygons,'use_smooth',1,np.bool_)),'keys':None if keys is None else [(k.name,k.relative_key.name,k.value,bh(keycoords(k)))for k in keys.key_blocks]}
def active_xform(o,dep):
 e=o.evaluated_get(dep);a=coords(e.data).astype(np.float64);M=np.array(e.matrix_world,float);return a@M[:3,:3].T+M[:3,3],e.data,M
def signatures(s,p):
 switch(s);c={};return {role(o,p):sig(o,c)for o in s.objects if o.type=='MESH'}
def legacy_graphs():
 c={};return {'materials':{m.name:mat(m,c)for m in bpy.data.materials},'node_groups':{g.name:graph(g,c)for g in bpy.data.node_groups}}
def expected_weights(m,n_old,n_new):
 if 'vertex_weights' in m:
  V=m['vertex_weights'];V=[V[str(i)] for i in range(n_new)] if isinstance(V,dict) else V
  assert len(V)==n_new
 else:
  q=m.get('new_vertex_weights',{});assert n_new>=n_old and set(map(int,q))==set(range(n_old,n_new));V=[[(i,1.)]for i in range(n_old)]+[q[str(i)] for i in range(n_old,n_new)]
 width=max(len(x)for x in V);ii=np.zeros((n_new,width),np.int32);ww=np.zeros((n_new,width),float)
 for i,row in enumerate(V):
  seen=set()
  for j,(k,w) in enumerate(row):
   k=int(k);w=float(w);assert 0<=k<n_old and np.isfinite(w) and 0<=w<=1 and k not in seen;seen.add(k);ii[i,j]=k;ww[i,j]=w
  assert abs(ww[i].sum()-1)<1e-7
 return ii,ww
def interpolate(A,ii,ww):
 X=A[ii].astype(np.float64);w=ww
 while w.ndim<X.ndim:w=w[...,None]
 return (X*w).sum(axis=1)
def units(ii,ww):
 q=(ww==1).sum(axis=1)==1
 return q,ii[np.arange(len(ii)),np.argmax(ww,axis=1)]
def err(A,B):
 assert A.shape==B.shape,(A.shape,B.shape)
 return float(np.max(np.abs(A.astype(float)-B.astype(float)))) if A.size else 0.
def parent_contract(T,U,parents,ii,ww):
 assert len(parents)==len(U) and np.min(parents)>=0 and np.max(parents)<len(T)
 old=T[parents];cb=np.zeros((len(U),3,3),float)
 for j in range(3):
  for k in range(ii.shape[1]):
   p=ii[U[:,j],k];w=ww[U[:,j],k];match=p[:,None]==old
   assert np.all(match.sum(1)[w>1e-9]==1),'child crosses parent boundary'
   cb[:,j,:]+=match*w[:,None]
 assert np.max(np.abs(cb.sum(axis=2)-1))<1e-7
 signed=np.linalg.det(cb);assert np.min(signed)>1e-12
 area=np.bincount(parents,weights=signed,minlength=len(T));assert np.max(np.abs(area-1))<1e-6,('parent coverage',float(np.max(np.abs(area-1))))
 return cb
def compare_attribute(a,b,ii,ww,parents,cb,U,T):
 assert (a.domain,a.data_type)==(b.domain,b.data_type),(a.name,'domain/type')
 A=attr(a);B=attr(b);exact=a.data_type in ('BOOLEAN','INT','INT8','INT32_2D')
 if a.domain=='POINT':
  q,i=units(ii,ww);assert np.array_equal(A[i[q]],B[q]),(a.name,'old exact or mapped unit row')
  if a.data_type=='BYTE_COLOR':
   # Blender stores sRGB bytes but interpolates shader-facing linear colors.
   A=propseq(a.data,'color',4);B=propseq(b.data,'color',4);tol=.0091
  else:tol=0. if exact else 1.2e-7
  E=interpolate(A,ii,ww)
 elif a.domain=='FACE':
  E=A[parents];tol=0.
 elif a.domain=='CORNER':
  shp=A.shape[1:];Q=A.reshape((len(T),3,*shp))[parents].astype(float);E=np.einsum('ijk,ik...->ij...',cb,Q).reshape(B.shape);tol=0. if exact else 2e-6
 elif a.domain=='EDGE':
  # EDGE mapping is checked separately from source vertex pair supports.
  return None
 else:raise ValueError((a.name,a.domain))
 d=err(B,E);assert d<=tol,(a.name,a.domain,d,tol)
 return d
def angles(a,b):
 aa=a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-18);bb=b/np.maximum(np.linalg.norm(b,axis=-1,keepdims=True),1e-18)
 return np.degrees(np.arccos(np.clip(np.sum(aa*bb,axis=-1),-1,1)))
def qstats(x):return [float(y) for y in np.quantile(x,[0,.5,.95,.99,1])] if len(x) else []
def edge_attr(a,b,m,n,ii,ww):
 A=attr(a);B=attr(b);pairs={tuple(sorted(e.vertices)):e.index for e in m.edges};J=[]
 for e in n.edges:
  x,y=e.vertices;v=set(ii[x,ww[x]>1e-8])|set(ii[y,ww[y]>1e-8]);k=pairs.get(tuple(sorted(v))) if len(v)==2 else None
  if k is not None:J.append((e.index,k))
  # new interior edges cannot acquire artificial sharpness
  elif a.name=='sharp_edge':assert not bool(B[e.index]),('artificial sharp edge',e.index)
 if J:
  j,k=np.array(J).T;assert np.array_equal(B[j],A[k]),(a.name,'old edge semantics')
 return len(J)
def shape_sig(o):return [] if o.data.shape_keys is None else list(o.data.shape_keys.key_blocks)
def check_edge_semantics(old,new,ii,ww):
 source={tuple(sorted(e.vertices)):e for e in old.edges};mapped=0
 for e in new.edges:
  x,y=e.vertices;v=set(ii[x,ww[x]>1e-8])|set(ii[y,ww[y]>1e-8]);k=source.get(tuple(sorted(v))) if len(v)==2 else None
  if k is not None:
   assert (e.use_edge_sharp,e.use_seam)==(k.use_edge_sharp,k.use_seam),('inherited edge flag',e.index);mapped+=1
  else:assert not e.use_edge_sharp and not e.use_seam,('new interior crease/seam',e.index)
 return mapped
def check_role(a,b,m):
 old,new=a.data,b.data;T,U=tri(old),tri(new);ii,ww=expected_weights(m,len(old.vertices),len(new.vertices))
 par=m.get('triangle_parent')
 if par is None:assert np.array_equal(T,U);par=np.arange(len(T))
 elif isinstance(par,dict):par=[par[str(i)]for i in range(len(U))]
 par=np.asarray(par,np.int32);cb=parent_contract(T,U,par,ii,ww)
 if 'new_triangles' in m:assert np.array_equal(U,np.asarray(m['new_triangles'],np.int32)),('native vs authored triangle rows',a.name)
 if 'new_loop_parent_weights' in m:
  X=np.asarray(m['new_loop_parent_weights'],float).reshape(cb.shape);assert np.max(np.abs(X-cb))<1e-8,('loop provenance',a.name)
 c={};assert mats(a,c)==mats(b,c),(a.name,'slot/graph drift')
 assert vis(a)==vis(b)
 assert np.array_equal(np.array(a.matrix_world),np.array(b.matrix_world))
 assert np.array_equal(propseq(old.polygons,'use_smooth',1,np.bool_)[par],propseq(new.polygons,'use_smooth',1,np.bool_))
 assert np.array_equal(propseq(old.polygons,'material_index',1,np.int32)[par],propseq(new.polygons,'material_index',1,np.int32)),(a.name,'polygon material index')
 assert old.has_custom_normals==new.has_custom_normals,(a.name,'custom normal policy changed')
 ao,bb=({k:v for k,v in userattrs(m).items() if k not in ('sharp_face','material_index','sharp_edge')}for m in (old,new));assert set(ao)==set(bb),(a.name,'attributes set',set(ao)^set(bb))
 assert list(old.uv_layers.keys())==list(new.uv_layers.keys())
 es={'mapped_edge_flags':check_edge_semantics(old,new,ii,ww)}
 for k,x in ao.items():
  es[k]=edge_attr(x,bb[k],old,new,ii,ww) if x.domain=='EDGE' else compare_attribute(x,bb[k],ii,ww,par,cb,U,T)
 ga,wa=group_array(a);gb,wb=group_array(b);assert ga==gb and [q.lock_weight for q in a.vertex_groups]==[q.lock_weight for q in b.vertex_groups]
 unit,ids=units(ii,ww);assert np.array_equal(wa[ids[unit]],wb[unit])
 assert err(interpolate(wa,ii,ww),wb)<1.2e-7
 assert err(coords(new),interpolate(coords(old),ii,ww))<1.2e-7
 ak=shape_sig(a);bk=shape_sig(b);oldnames=[k.name for k in ak];newnames=[k.name for k in bk];extra=[k for k in newnames if k not in oldnames]
 assert [k for k in newnames if k in oldnames]==oldnames and extra==([m['new_key']] if m.get('new_key') else []),(a.name,'shape keys')
 sk={}
 for q in ak:
  r=b.data.shape_keys.key_blocks[q.name];assert (q.value,q.relative_key.name,q.slider_min,q.slider_max,q.mute,q.interpolation,q.vertex_group)==(r.value,r.relative_key.name,r.slider_min,r.slider_max,r.mute,r.interpolation,r.vertex_group)
  x=keycoords(q);y=keycoords(r);assert np.array_equal(x[ids[unit]],y[unit]),(a.name,q.name,'exact survivor')
  sk[q.name]=err(y,interpolate(x,ii,ww));assert sk[q.name]<1.2e-7
 delta=np.zeros((len(new.vertices),3))
 if extra:
  delta=np.asarray(m['world_delta_m'],float);assert delta.shape==(len(new.vertices),3) and np.isfinite(delta).all()
  q=b.data.shape_keys.key_blocks[extra[0]]
  assert q.relative_key.name=='Basis' and not q.mute
  actual=(keycoords(q).astype(float)-keycoords(q.relative_key).astype(float))@np.array(b.matrix_world,float)[:3,:3].T
  assert err(actual,delta)<1.2e-7,('explicit key delta',err(actual,delta))
  if m.get('locked_vertex_ids'):assert np.max(np.abs(delta[np.asarray(m['locked_vertex_ids'],np.int32)]))<1e-12,('explicit locked displacement',a.name)
 else:assert 'world_delta_m' not in m or np.max(np.abs(m['world_delta_m']))<1e-12
 # A material-face transition or eye contact host must not be retessellated or moved.
 oldmat=propseq(old.polygons,'material_index',1,np.int32);protected=set(np.where(oldmat!=0)[0].tolist())
 if ga:
  e24=[j for j,name in enumerate(ga)if name.startswith('E24 ')]
  if e24:
   pv=np.any(wa[:,e24]>0,axis=1);protected.update(np.where(pv[T].any(axis=1))[0].tolist())
 for name in ('host_parent_triangles','locked_parent_triangles'):
  protected.update(map(int,m.get(name,[])))
 if protected:
  for i in protected:
   J=np.flatnonzero(par==i);assert len(J)==1 and np.array_equal(U[J[0]],T[i]),(a.name,'protected parent',i)
   assert np.max(np.abs(delta[U[J[0]]]))<1e-12,(a.name,'protected delta',i)
 # Material field at arbitrary point of every child is same old affine field:
 # use independent corner reconstruction, not only vertex storage.
 for name in ['D311_'+f for f in FIELDS]:
  if name not in ao:continue
  A=attr(ao[name]);B=attr(bb[name]);Q=A[T[par]].astype(float);E=np.einsum('ijk,ik...->ij...',cb,Q)
  assert err(B[U],E)<1.2e-7,(a.name,name,'per-corner field')
 return {'vertex_old':len(old.vertices),'vertex_new':len(new.vertices),'tri_old':len(T),'tri_new':len(U),'point_corner_face_attr_errors':es,'keys':sk,'map_unit_rows':int(unit.sum()),'role_slots':mats(b,c),'protected_parent_count':len(protected),'explicit_delta_max_m':float(np.linalg.norm(delta,axis=1).max()),'_state':(ii,ww,par,cb,T,U,delta)}
def seam_report(A,B):
 a=A.objects[AP+FACE];s=A.objects[AP+SUPPORT];b=B.objects[BP+FACE];t=B.objects[BP+SUPPORT]
 dep=switch(A);av,am,_=active_xform(a,dep);sv,sm,_=active_xform(s,dep)
 def nv(m):
  q=norm(m).reshape((-1,3));idx=propseq(m.loops,'vertex_index',1,np.int32);r=np.zeros((len(m.vertices),3));np.add.at(r,idx,q);return r/np.maximum(np.linalg.norm(r,axis=1,keepdims=True),1e-20)
 an,sn=nv(am),nv(sm)
 dep=switch(B);bv,bm,_=active_xform(b,dep);tv,tm,_=active_xform(t,dep);bn,tn=nv(bm),nv(tm)
 def nearest(x,y):
  kd=KDTree(len(y))
  for i,p in enumerate(y):kd.insert(p,i)
  kd.balance();return [(i,j,d)for i,p in enumerate(x)for _,j,d in [kd.find(p)]if d<=1e-6]
 x=nearest(av,sv);y=nearest(bv,tv)
 X={(i,j)for i,j,d in x};Y={(i,j)for i,j,d in y};assert X<=Y,'existing seam pair missing'
 xi,xj=np.array(sorted(X)).T;yi,yj=np.array(sorted(Y)).T
 aa=angles(an[xi],sn[xj]);ba=angles(bn[xi],tn[xj]);by=angles(bn[yi],tn[yj])
 return {'original_pairs':len(x),'new_pairs':len(y),'new_max_gap_m':max((d for i,j,d in y),default=None),'old_normal_angle_deg_q':qstats(aa),'new_old_pair_normal_angle_deg_q':qstats(ba),'new_all_pair_angle_deg_q':qstats(by),'old_pair_normal_angle_change_abs_deg_q':qstats(np.abs(ba-aa))}
def verify_coupling(B,states):
 # Native support follows the actual face key through an ordinary single-property driver.
 # Never set the driven key manually during state replay.
 if not all(r in states and states[r][0].get('new_key') for r in (FACE,SUPPORT)):return None
 f=B.objects[BP+FACE].data.shape_keys;u=B.objects[BP+SUPPORT].data.shape_keys
 name=states[FACE][0]['new_key'];other=states[SUPPORT][0]['new_key'];assert name==other
 fk=f.key_blocks[name];uk=u.key_blocks[other]
 assert not f.animation_data or not f.animation_data.drivers
 D=u.animation_data.drivers;assert len(D)==1
 d=D[0];assert d.data_path==uk.path_from_id('value') and d.driver.type=='AVERAGE' and not d.mute
 V=d.driver.variables;assert len(V)==1 and V[0].type=='SINGLE_PROP'
 t=V[0].targets[0];assert t.id==f and t.id_type=='KEY' and t.data_path==fk.path_from_id('value')
 return (name,uk)
def verify_poses(A,B,states):
 saved={};roles={};keys=set();coupling=verify_coupling(B,states)
 for s,p in ((A,AP),(B,BP)):
  for role in states:
   o=s.objects[p+role];kb=shape_sig(o)
   for k in kb:
    if k.name in (NKEY,PKEY) or (s==B and k.name==states[role][0].get('new_key') and not(coupling and role==SUPPORT)):saved[k]=k.value;keys.add(k.name)
 try:
  tests=[]
  for n in (0.,.5,1.):
   for p in (0.,.5,1.):
    dep=switch(A);old={}
    for role,(m,S) in states.items():
     o=A.objects[AP+role];K=o.data.shape_keys
     if K:
      for q,x in ((NKEY,n),(PKEY,p)):
       if q in K.key_blocks:K.key_blocks[q].value=x
    bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get()
    for role,(m,S) in states.items():
     o=A.objects[AP+role];Q,mesh,M=active_xform(o,dep);old[role]=(Q,norm(mesh))
    for dose in ((0.,.5,1.) if any(m.get('new_key') for m,S in states.values()) else (0.,)):
     dep=switch(B)
     for role,(m,S) in states.items():
      o=B.objects[BP+role];K=o.data.shape_keys
      if K:
       for k,x in ((NKEY,n),(PKEY,p),(m.get('new_key'),dose)):
        if k and k in K.key_blocks and not(coupling and role==SUPPORT and k==coupling[0]):K.key_blocks[k].value=x
     bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get()
     if coupling:assert abs(float(coupling[1].value)-dose)<1e-7,('driver pose mismatch',dose,coupling[1].value)
     for role,(m,S) in states.items():
      ii,ww,par,cb,T,U,delta=S;a,an=old[role]
      o=B.objects[BP+role];b,mesh,M=active_xform(o,dep);e=interpolate(a,ii,ww)+dose*delta
      d=float(np.max(np.linalg.norm(b-e,axis=1)));assert d<2e-7,('evaluated pose',role,n,p,dose,d)
      for name in ['D311_'+f for f in FIELDS]:
       if name in o.data.attributes:assert np.array_equal(attr(o.data.attributes[name]),attr(mesh.attributes[name])),('evaluated field drift',role,name,n,p,dose)
      if n==1 and p==0 and dose in (0.,1.):
       ca=a[T[par]];cbx=b[U];ga=np.cross(ca[:,1]-ca[:,0],ca[:,2]-ca[:,0]);gb=np.cross(cbx[:,1]-cbx[:,0],cbx[:,2]-cbx[:,0]);ag=angles(ga,gb)
       va=an.reshape((-1,3,3))[par];va=np.einsum('ijk,ikl->ijl',cb,va).reshape((-1,3));vb=norm(mesh);nv=angles(va,vb)
       srcchild=np.einsum('ijk,ikl->ijl',cb,ca);Ea=np.transpose(srcchild[:,1:]-srcchild[:,:1],(0,2,1));Eb=np.transpose(cbx[:,1:]-cbx[:,:1],(0,2,1))
       Ga=Ea.transpose(0,2,1)@Ea;Gb=Eb.transpose(0,2,1)@Eb;Li=np.linalg.inv(np.linalg.cholesky(Ga));stretch=np.sqrt(np.maximum(np.linalg.eigvalsh(Li@Gb@Li.transpose(0,2,1)),0.))
       roles.setdefault(role,{})[str(dose)]={'min_principal_stretch_q':qstats(stretch[:,0]),'max_principal_stretch_q':qstats(stretch[:,1]),'geometric_normal_angle_deg_q':qstats(ag),'shading_normal_angle_deg_q':qstats(nv),'area_ratio_q':qstats(np.linalg.norm(gb,axis=1)/np.maximum(np.linalg.norm(ga,axis=1)*np.linalg.det(cb),1e-20))}
      tests.append([role,n,p,dose,d])
  return {'count':len(tests),'max_m':max(t[-1]for t in tests),'states':tests,'normal_and_area_diagnostics':roles,'native_coupling_verified':bool(coupling)}
 finally:
  for k,x in saved.items():k.value=x
  switch(B)
def verify(args):
 baseline=json.loads(args.baseline.read_text());A,B=scene(AIDX),scene(BIDX);oldsign=signatures(A,AP);assert json.loads(js(oldsign))==baseline['roles'],'archived source native role drift'
 G=legacy_graphs()
 for kind,items in baseline['graphs'].items():
  for k,x in items.items():assert G[kind].get(k)==x,('historical changed',kind,k)
 a={role(o,AP):o for o in A.objects if o.type=='MESH'};b={role(o,BP):o for o in B.objects if o.type=='MESH'};assert set(a)==set(b)
 if args.map:
  raw=json.loads(args.map.read_text());mp=raw.get('roles',raw.get('maps'));assert isinstance(mp,dict)
 else:mp={}
 assert set(mp)<=set(a)
 # Switch both scenes once before using world matrices.
 switch(A);switch(B);c={};out={};states={}
 for k in a:
  if k not in mp:
   z=sig(b[k],c);assert z==oldsign[k],('unmapped mesh changed',k,[x for x in z if z[x]!=oldsign[k][x]])
   out[k]={'exact':True}
  else:
   z=check_role(a[k],b[k],mp[k]);states[k]=(mp[k],z.pop('_state'));out[k]=z
 if not states:
  # Identity carrier includes actual face and support pose witness.
  for k in (FACE,SUPPORT):
   z=check_role(a[k],b[k],{});states[k]=({},z.pop('_state'))
 seam=seam_report(A,B);poses=verify_poses(A,B,states)
 assert seam['new_pairs']>=seam['original_pairs'],('loss of existing seam',seam)
 return {'source_sha':sha(bpy.data.filepath),'baseline_sha':baseline['source_sha'],'history_graph_count':sum(map(len,baseline['graphs'].values())),'roles':out,'seam':seam,'poses':poses}
def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=('freeze','verify'));p.add_argument('--baseline',type=Path);p.add_argument('--map',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--expected-sha',required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
 assert sha(bpy.data.filepath)==a.expected_sha
 if a.mode=='freeze':r={'source_sha':sha(bpy.data.filepath),'roles':signatures(scene(AIDX),AP),'graphs':legacy_graphs()}
 else:r=verify(a)
 assert sha(bpy.data.filepath)==a.expected_sha
 a.out.write_text(json.dumps(r,indent=2,ensure_ascii=False)+'\n');print('D42_SURFACE_PASS',a.mode,'source_sha',a.expected_sha,'report',a.out,flush=True)
if __name__=='__main__':main()
