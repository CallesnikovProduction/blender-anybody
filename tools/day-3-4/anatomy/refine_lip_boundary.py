"""Conforming localized lip-boundary refinement. No source image information.
One shared midpoint on every native skin/vermilion interface edge. A bounded
chord-length Hermite displacement rounds the polygonal trail, with projected
altitude guards in both incident triangles; corners and all old vertices stay.
Existing triangle IDs outside the split set remain identical. New data and
shape keys replay deterministically; all attributes are interpolated only at
new points. Call only on isolated candidate with no dependent attachment on
any split triangle. Exact unsplit file retained as the rollback.
"""
import bpy,numpy as np,collections
from mathutils import Vector
from mouth_geometry import native,tree,nonincident,edges,area_normal,FACE,KEY

def curve_turn(P):
 d=np.roll(P,-1,axis=0)-P;u=d/np.linalg.norm(d,axis=1)[:,None];return np.degrees(np.arccos(np.clip(np.sum(np.roll(u,1,axis=0)*u,axis=1),-1,1)))
def cycle(E,P):
 adj=collections.defaultdict(list)
 for a,b in E:adj[a].append(b);adj[b].append(a)
 assert all(len(q)==2 for q in adj.values());start=max(adj,key=lambda i:P[i,2]);res=[start];last=-1
 while 1:
  cand=sorted(i for i in adj[res[-1]] if i!=last);i=cand[0]
  if i==start:break
  last=res[-1];res.append(i)
  if len(res)>len(adj):raise ValueError('Not a simple cycle')
 assert len(res)==len(adj);return res

def attr_values(a):
 k={'FLOAT':'value','FLOAT_VECTOR':'vector','BYTE_COLOR':'color','FLOAT_COLOR':'color','INT':'value','BOOLEAN':'value','FLOAT2':'vector'}[a.data_type]
 out=np.array([getattr(d,k) if k=='value' else tuple(getattr(d,k)) for d in a.data]);return k,out

def apply_boundary_refinement(scene,prefix='D34',config=None):
 if config is None or not scene.name.startswith('20 |'):raise ValueError('Isolated scene/config required')
 w=bpy.context.window;prev=w.scene;w.scene=scene;bpy.context.view_layer.update();o=scene.objects[prefix+' | '+FACE];old=o.data;new=None
 try:
  if set(o.users_scene)!={scene} or old.users!=1 or not old.shape_keys or KEY not in old.shape_keys.key_blocks or o.modifiers or old.shape_keys.animation_data:raise ValueError('Unexpected/shared data')
  P,T,mat,L=native(o);N=len(P);F=len(T);assert len(old.polygons)==F and len(old.vertices)==N and old.shape_keys.use_relative
  assert not old.has_custom_normals and not old.uv_layers, 'Unimplemented custom-normal/UV topology transfer'
  E=edges(T);boundary={e:f for e,f in E.items() if len(f)==2 and sorted(mat[f].tolist())==[0,1]};assert len(boundary)==20
  split=sorted({i for f in boundary.values() for i in f});assert len(split)==2*len(boundary)
  # Existing curve contract stores triangle indices. Face owner is zero on scalp.
  attachments={}
  for obj in scene.objects:
   if obj.type!='CURVES' or not obj.name.startswith(prefix+' | '):continue
   d=obj.data;tr=d.attributes.get('d33_attach_triangle');own=d.attributes.get('d33_attach_owner')
   if tr is None:raise ValueError('Unmapped attachment '+obj.name)
   ti=np.array([v.value for v in tr.data]);fi=np.ones(len(ti),bool) if own is None else np.array([v.value for v in own.data])==0;hit=np.isin(ti[fi],split)
   attachments[obj.name]={'face_attachments':int(fi.sum()),'intersect_split':int(hit.sum())}
   if hit.any():raise ValueError('Attachment crosses split triangle '+obj.name)
  loop=cycle(boundary,P);chain=P[loop];middle={};midpoints=[];metadata=[];altguard=float(config['projected_altitude_fraction']);cap=float(config['max_midpoint_offset_m'])
  for j,(a,b) in enumerate(zip(loop,np.roll(loop,-1))):
   a,b=int(a),int(b);p0=P[a];p1=P[b];pp=P[loop[(j-1)%len(loop)]];pn=P[loop[(j+2)%len(loop)]];d=p1-p0;lc=np.linalg.norm(d);ta=(p1-pp)*lc/(np.linalg.norm(p0-pp)+lc);tb=(pn-p0)*lc/(lc+np.linalg.norm(pn-p1));offset=(ta-tb)*.125
   e=tuple(sorted((a,b)));d2=d[[0,2]];le=np.linalg.norm(d2);cross=lambda u,v:float(u[0]*v[1]-u[1]*v[0]);alts=[]
   for f in boundary[e]:
    z=P[next(i for i in T[f] if i not in (a,b)),[0,2]]-p0[[0,2]];alts.append(abs(cross(d2,z))/le)
   perp=abs(cross(d2,offset[[0,2]]))/le;factor=min(1.,cap/max(np.linalg.norm(offset),1e-30),altguard*min(alts)/max(perp,1e-30))
   def parent_safe(fac):
    m=(p0+p1)*.5+fac*offset
    for k in boundary[e]:
     q=P[next(int(i) for i in T[k] if i not in (a,b))];n=np.cross(p1-p0,q-p0);n0=np.cross(m-p0,q-p0);n1=np.cross(p1-m,q-m);A=np.linalg.norm(n);B=np.linalg.norm(n0);C=np.linalg.norm(n1)
     if not (.86<=(B+C)/A<=1.14) or min(B,C)/A<config['min_child_area_fraction'] or min(n0@n/(A*B),n1@n/(A*C))<config['min_child_normal_dot']:return False
    return True
   if not parent_safe(factor):
    l,h=0.,factor
    for _ in range(24):
     f=(l+h)*.5
     if parent_safe(f):l=f
     else:h=f
    factor=l
   offset*=factor;v=(p0+p1)*.5+offset;mid=N+len(midpoints);middle[e]=mid;midpoints.append(v);metadata.append({'vertex':mid,'parents':[a,b],'t':.5,'offset_world_m':offset.tolist(),'projected_alt_guard_mm':min(alts)*1e3,'weight':factor})
  Q=np.vstack([P,midpoints]);TT=T.tolist();parent=list(range(F));mapping={}
  for k in split:
   t=list(T[k]);hits=[(j, middle.get(tuple(sorted((int(t[j]),int(t[(j+1)%3])))))) for j in range(3)];hits=[v for v in hits if v[1] is not None];assert len(hits)==1;j,mid=hits[0];a,b,c=[int(t[(j+i)%3]) for i in range(3)];TT[k]=[a,mid,c];second=len(TT);TT.append([mid,b,c]);parent.append(k);mapping[str(k)]=[k,second]
  TT=np.asarray(TT);parent=np.asarray(parent);newmat=mat[parent];unchanged=np.setdiff1d(np.arange(F),split);assert np.array_equal(TT[unchanged],T[unchanged]);
  olda,oldn=area_normal(P,T);newa,newn=area_normal(Q,TT);child_dot=np.sum(newn*oldn[parent],axis=1);splitkids=np.isin(parent,split);min_dot=float(child_dot[splitkids].min());area_ratios=[float(newa[mapping[str(k)]].sum()/olda[k]) for k in split];min_child=float(np.min(newa[splitkids]/olda[parent[splitkids]]))
  a,b=tree(P,T),tree(Q,TT);oldself=nonincident(a,T);newself=nonincident(b,TT)
  if oldself or newself or min_dot<config['min_child_normal_dot'] or min_child<config['min_child_area_fraction'] or min(area_ratios)<.85 or max(area_ratios)>1.15:raise ValueError('Invalid conforming split '+str((len(oldself),len(newself),min_dot,min_child,min(area_ratios),max(area_ratios))))
  # Exact existing external contacts, old contact triangles unchanged.
  contacts={}
  for x in scene.objects:
   if x==o or x.type!='MESH' or not x.name.startswith(prefix+' | '):continue
   v,t,*_=native(x);C=tree(v,t);I,J=set(a.overlap(C)),set(b.overlap(C))
   if I or J:contacts[x.name]=[len(I),len(J),len(J-I),len(I-J)]
   if I!=J:raise ValueError('External dependency contact changed '+x.name)
  # New boundary geometry metrics: actual edge loop and tangent deflection.
  nextloop=[]
  for x,y in zip(loop,np.roll(loop,-1)):nextloop.extend((x,middle[tuple(sorted((int(x),int(y))))]))
  nextP=Q[nextloop];old_turn=curve_turn(chain[:,[0,2]]);new_turn=curve_turn(nextP[:,[0,2]])
  tlen=lambda X:np.linalg.norm(np.roll(X,-1,axis=0)-X,axis=1)
  r={'old_vertices':N,'new_vertices':len(Q),'old_triangles':F,'new_triangles':len(TT),'split_original_triangles':split,'original_to_children':mapping,'new_midpoints':metadata,'boundary_turn2d_before_deg':np.percentile(old_turn,[50,95,100]).tolist(),'boundary_turn2d_after_deg':np.percentile(new_turn,[50,95,100]).tolist(),'old_anchor_turn_after_deg':np.percentile(new_turn[::2],[50,95,100]).tolist(),'boundary_max_edge_before_mm':float(max(tlen(chain))*1e3),'boundary_max_edge_after_mm':float(max(tlen(nextP))*1e3),'max_mid_offset_mm':float(max(np.linalg.norm(np.array([m['offset_world_m'] for m in metadata]),axis=1))*1e3),'child_normal_dot_min':min_dot,'child_area_fraction_min':min_child,'parent_area_ratio_minmax':[min(area_ratios),max(area_ratios)],'existing_curve_attachment':attachments,'external_contact_pairs':contacts,'self_overlap':len(newself),'uv_layers':0,'custom_normals':False}
  if max(new_turn)>max(old_turn)+1e-8:raise ValueError('Boundary cusp worsened')
  # Preserve raw Basis and every active key unchanged at inherited IDs. New
  # key points get the same centerline offset and averaged parent key delta.
  keydata=old.shape_keys;keydesc=[];inv=np.array(o.matrix_world.inverted().to_3x3());off=np.array([m['offset_world_m'] for m in metadata])@inv.T;pa=np.array([m['parents'] for m in metadata]);
  for k in keydata.key_blocks:
   v=np.array([tuple(x.co) for x in k.data]);keydesc.append((k.name,np.vstack([v,v[pa].mean(1)+off]),k.value,k.slider_min,k.slider_max,k.interpolation,k.relative_key.name,k.vertex_group,k.mute))
  oldpoints=np.array([tuple(v.co) for v in old.vertices]);raw_new=np.vstack([oldpoints,oldpoints[pa].mean(1)+off]);slots=[(m.link,m.material) for m in o.material_slots];mats=list(old.materials);groups=[(g.name,g.lock_weight,[(v.index,k.weight) for v in old.vertices for k in v.groups if k.group==g.index]) for g in o.vertex_groups];active_group=o.vertex_groups.active_index;active_key=o.active_shape_key_index;assert not any(i in pa for name,lock,gg in groups for i,weight in gg)
  attrs={}
  for at in old.attributes:
   if at.name.startswith('.') or at.name in ('position','material_index','sharp_face','sharp_edge'):continue
   if at.domain!='POINT' or at.data_type not in ('FLOAT','FLOAT_VECTOR','FLOAT_COLOR','BYTE_COLOR','INT','BOOLEAN','FLOAT2'):raise ValueError('Unknown topology attribute '+at.name)
   k,v=attr_values(at)
   if at.data_type in ('INT','BOOLEAN'):
    if np.any(v[pa[:,0]]!=v[pa[:,1]]):raise ValueError('Discrete midpoint ambiguity '+at.name)
    add=v[pa[:,0]]
   else:add=v[pa].mean(1)
   attrs[at.name]=(at.data_type,k,v,np.concatenate([v,add],axis=0))
  new=bpy.data.meshes.new(old.name+' • locally refined lip boundary');new.from_pydata(raw_new.tolist(),[],TT.tolist());new.update()
  for m in mats:new.materials.append(m)
  for i,p in enumerate(new.polygons):p.material_index=int(newmat[i]);p.use_smooth=old.polygons[int(parent[i])].use_smooth;p.select=old.polygons[int(parent[i])].select
  for i,v in enumerate(new.vertices):v.select=old.vertices[i].select if i<N else False
  em={tuple(sorted(e.vertices[:])):e for e in old.edges}
  for e in new.edges:
   a0,b0=sorted(e.vertices[:]);src=em.get((a0,b0));e.use_edge_sharp=src.use_edge_sharp if src else False;e.select=src.select if src else False
  for name,(typ,k,prior,full) in attrs.items():
   at=new.attributes.new(name=name,type=typ,domain='POINT')
   for d,v in zip(at.data,full):setattr(d,k,v.item() if np.ndim(v)==0 else tuple(v))
   _,got=attr_values(at)
   if not np.array_equal(got[:N],prior):raise ValueError('Old attribute changed '+name)
  if old.color_attributes.active_color:new.color_attributes.active_color=new.color_attributes[old.color_attributes.active_color.name]
  o.data=new
  for s,(link,m) in zip(o.material_slots,slots):s.link=link;s.material=m
  if len(o.vertex_groups)!=0:raise ValueError('Replacement mesh has unexpected vertex groups')
  for name,lock,gg in groups:
   g=o.vertex_groups.new(name=name);g.lock_weight=lock;by=collections.defaultdict(list)
   for i,weight in gg:by[weight].append(i)
   for weight,idx in by.items():g.add(idx,weight,'REPLACE')
  o.vertex_groups.active_index=active_group
  for name,Praw,val,sm,sx,intr,rel,vg,mute in keydesc:
   k=o.shape_key_add(name=name,from_mix=False);k.data.foreach_set('co',Praw.astype(np.float32).ravel());k.slider_min=sm;k.slider_max=sx;k.interpolation=intr;k.vertex_group=vg;k.mute=mute;k.value=val
  for name,_,_,_,_,_,rel,_,_ in keydesc:o.data.shape_keys.key_blocks[name].relative_key=o.data.shape_keys.key_blocks[rel]
  # The inherited E24 raw mesh and Basis intentionally differ. Preserve both;
  # raw vertex storage is restored independently of every shape key.
  o.data.vertices.foreach_set('co',raw_new.astype(np.float32).ravel());o.data.update();o.active_shape_key_index=active_key
  bpy.context.view_layer.update();actual=native(o);err=float(np.max(np.linalg.norm(actual[0]-Q,axis=1)));r['native_replay_um']=err*1e6;r['old_xyz_exact']=bool(np.array_equal(actual[0][:N],P));r['old_triangle_ids_exact_outside_split']=bool(np.array_equal(actual[1][unchanged],T[unchanged]));r['old_raw_keys_exact']=all(np.array_equal(np.array([tuple(x.co) for x in o.data.shape_keys.key_blocks[name].data])[:N],K[:N]) for name,K,*_ in keydesc);r['expected_tri_order_exact']=bool(np.array_equal(actual[1],TT));r['old_attributes_exact']=True;r['old_vertex_groups_exact']=groups==[(g.name,g.lock_weight,[(v.index,k.weight) for v in o.data.vertices for k in v.groups if k.group==g.index]) for g in o.vertex_groups];r['old_active_indices_exact']=o.vertex_groups.active_index==active_group and o.active_shape_key_index==active_key;r['old_raw_mesh_exact']=bool(np.array_equal(np.array([tuple(v.co) for v in o.data.vertices])[:N],oldpoints))
  if err>1e-7 or not all(r[k] for k in ('old_xyz_exact','old_triangle_ids_exact_outside_split','old_raw_keys_exact','expected_tri_order_exact','old_raw_mesh_exact','old_vertex_groups_exact','old_active_indices_exact')):raise ValueError(r)
  # Independent exact root nearest-surface contract is downstream; actual
  # stored attachment triangles remain byte-identical and no split carrier.
  if old.users==0:bpy.data.meshes.remove(old)
  return r
 except:
  if new is not None:
   if o.data==new:o.data=old
   if new.users==0:bpy.data.meshes.remove(new)
  raise
 finally:w.scene=prev
