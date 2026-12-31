"""One true outward closed ocular envelope from the existing visible source.
Use exact native coincident rim, source faces, UV and existing opaque shader.
Old optical meshes are preserved as inactive diagnostic records, not rendered
or considered active external seating after this explicit representation change.
"""
import bpy,numpy as np,sys,json,hashlib,itertools
from pathlib import Path
from exterior_plan import plan
F='FaceFit and folded lid margins'
def sha(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def helper(c):
 sys.path.insert(0,str(Path(c['helper_path']).resolve()));import refine_native as R
 return R
def mesh_build(scene,sc,co,q,prefix,side):
 P,T,E,L=q['P'],q['T'],q['ordered_edges'],q['loop_edges'];assert sc.type==co.type=='MESH'and not sc.modifiers and not co.modifiers and sc.data.shape_keys is None and co.data.shape_keys is None;assert np.array_equal(np.array(sc.matrix_world),np.eye(4))and np.array_equal(np.array(co.matrix_world),np.eye(4));assert not sc.data.has_custom_normals and not co.data.has_custom_normals
 sslot=sc.material_slots[0];cslot=co.material_slots[0];assert sslot.link==cslot.link=='OBJECT' and sslot.material==cslot.material;effective=sslot.material
 m=bpy.data.meshes.new(prefix+' | True exterior ocular mesh '+side);m.vertices.add(len(P));m.vertices.foreach_set('co',P.astype(np.float32).ravel());m.edges.add(len(E));m.edges.foreach_set('vertices',E.astype(np.int32).ravel());m.loops.add(T.size);m.loops.foreach_set('vertex_index',T.astype(np.int32).ravel());m.loops.foreach_set('edge_index',L.astype(np.int32));m.polygons.add(len(T));m.polygons.foreach_set('loop_start',3*np.arange(len(T),dtype=np.int32));m.update(calc_edges=False,calc_edges_loose=True);assert not m.validate(verbose=False,clean_customdata=False);m.calc_loop_triangles();assert np.array_equal(np.array([tuple(x.vertices)for x in m.loop_triangles]),T)and np.array_equal(np.array([tuple(e.vertices)for e in m.edges]),E)and np.array_equal(np.array([l.edge_index for l in m.loops]),L)
 for fallback in (sc.data.materials[0],co.data.materials[0]):m.materials.append(fallback)
 for i,p in enumerate(m.polygons):
  r=int(q['source_role'][i]);o=(sc,co)[r];j=int(q['source_parent'][i]);old=o.data.polygons[j];p.material_index=r;p.use_smooth=old.use_smooth;p.select=old.select
 for i,j in enumerate(q['sclera_keep_vertices']):m.vertices[i].select=sc.data.vertices[int(j)].select
 for i,j in enumerate(q['cornea_keep_vertices']):m.vertices[i+len(q['sclera_keep_vertices'])].select=co.data.vertices[int(j)].select
 em={}
 for o,mp in ((sc,q['sclera_to_outer']),(co,q['cornea_to_outer'])):
  for e in o.data.edges:
   v=mp[list(e.vertices)]
   if min(v)<0:continue
   k=tuple(sorted(map(int,v)));p=em.get(k,(False,False,False));em[k]=(p[0]or e.use_edge_sharp,p[1]or e.use_seam,p[2]or e.select)
 seam={tuple(sorted(q['cornea_to_outer'][list(e.vertices)]))for e in co.data.edges if set(e.vertices)<=set(q['source_rim_cornea'].tolist())}
 for e in m.edges:
  k=tuple(sorted(e.vertices));sharp,se,sel=em[k];e.use_edge_sharp=sharp and k not in seam;e.use_seam=se;e.select=sel
 for n,z in q['fields'].items():
  typ='FLOAT_VECTOR'if z.ndim==2 else 'FLOAT';at=m.attributes.new(n,typ,'POINT');at.data.foreach_set('vector'if z.ndim==2 else 'value',z.astype(np.float32).ravel());read=np.array([tuple(x.vector)if z.ndim==2 else x.value for x in at.data]);assert np.array_equal(read,z),(n,'field')
 uv=m.uv_layers.new(name='EYE_OPTIC_XZ');uv.data.foreach_set('uv',q['uv'].astype(np.float32).ravel());assert np.array_equal(np.array([tuple(x.uv)for x in uv.data]),q['uv'])
 # Native face provenance enables downstream render/first-hit old role separation.
 for name,z in [('D49_ExteriorSourceRole',q['source_role']),('D49_ExteriorSourceParent',q['source_parent'])]:
  at=m.attributes.new(name,'INT','FACE');at.data.foreach_set('value',z.astype(np.int32))
 m.update();o=bpy.data.objects.new(prefix+' | Ocular outer envelope '+side,m);assert len(sc.users_collection)==1;sc.users_collection[0].objects.link(o);assert set(o.users_scene)=={scene}
 for slot in o.material_slots:slot.link='OBJECT';slot.material=effective
 assert list(m.materials)==[sc.data.materials[0],co.data.materials[0]] and not m.has_custom_normals
 o['d49_geometry_contract']='One true closed external sclera + corneal FRONT, opaque inherited D41 approximation';o['d49_old_scleral_record']=sc.name;o['d49_old_corneal_record']=co.name
 for old in (sc,co):
  old.hide_render=True;old.hide_viewport=True;old['d49_inactive_optical_record']=True;old['d49_active_replacement']=o.name
 return o
def apply_exterior(scene,prefix,config):
 c=config;R=helper(c);assert scene.name.startswith(c['scene_number']+' |') and sha(c['native_path'])==c['native_sha256'];a=np.load(c['native_path']);bpy.context.window.scene=scene;bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study'];bpy.context.view_layer.update()
 face=scene.objects[prefix+' | '+F];P,T,M,N=R.native(face,True);assert np.array_equal(P,a[F+'__P'])and np.array_equal(T,a[F+'__T'])
 eyes={s:(scene.objects[prefix+' | Scleral volume '+s],scene.objects[prefix+' | Corneal shell '+s])for s in ('R','L')};plans={s:plan(a,s,c)for s in eyes}
 old={o.name:R.native(o,True)for o in scene.objects if o.type=='MESH'and o!=face};refs={n:R.tree(z)for n,z in old.items()};save={k.name:float(k.value)for k in face.data.shape_keys.key_blocks if k.name!='Basis'};states=json.load(open(c['states_path']))['states'];assert len(states)==c['expected_states']
 allsrc=set(o.name for v in eyes.values()for o in v)
 # Actual pre-edit original exterior classifier: use exact retained source faces
 # rather than changing old closed scleral/optical pair definitions.
 exterior_ref={}
 for s,(sc,co)in eyes.items():
  q=plans[s];aa=old[sc.name];bb=old[co.name];assert np.array_equal(aa[0],a['Scleral volume '+s+'__P'])and np.array_equal(bb[0],a['Corneal shell '+s+'__P'])
  exterior_ref[s]=(R.tree((aa[0],aa[1][q['sclera_outer_parents']],None,None)),R.tree((bb[0],bb[1][q['cornea_front_parents']],None,None)))
 def state(st):
  for k,v in save.items():face.data.shape_keys.key_blocks[k].value=st.get(k,v)
  bpy.context.view_layer.update()
 base=[]
 for st in states:
  state(st);z=R.native(face,True);X=R.tree(z);cc={n:set(X.overlap(b))for n,b in refs.items()};ext={}
  for s,(sc,co)in eyes.items():
   q=plans[s];v=[]
   for b,pa,k in zip(exterior_ref[s],(q['sclera_outer_parents'],q['cornea_front_parents']),(0,1)):v.extend((int(i),k,int(pa[j]))for i,j in X.overlap(b))
   ext[s]=set(v)
  base.append((z,R.nonincident(X,T),cc,ext,R.witnesses({F:z},{F:X},c)))
 state({});new={s:mesh_build(scene,*eyes[s],q,prefix,s)for s,q in plans.items()};bpy.context.view_layer.update();native={s:R.native(o,True)for s,o in new.items()};tr={s:R.tree(z)for s,z in native.items()};seam_report={}
 for s,z in native.items():
  q=plans[s];err=float(np.max(np.linalg.norm(z[0]-q['P'],axis=1)));assert err<=c['replay_tol_m']and np.array_equal(z[1],q['T'])and np.array_equal(z[2],q['source_role']);assert not R.nonincident(tr[s],z[1]),('true exterior self',s)
  # Normal averaging at the 128 welded seam is a real display change; report
  # inherited non-seam and seam independently, no authored custom normals.
  sc,co=eyes[s];prev=np.concatenate([old[sc.name][3][q['sclera_outer_parents']],old[co.name][3][q['cornea_front_parents']]]);d=np.degrees(np.arccos(np.clip(np.einsum('ijk,ijk->ij',prev,z[3]),-1,1)));ism=np.isin(z[1],q['cornea_to_outer'][q['source_rim_cornea']]);seam_report[s]={'world_replay_m':err,'vertices':len(z[0]),'triangles':len(z[1]),'signed_volume_m3':q['signed_volume_m3'],'seam_corner_angle_p95_max_deg':[float(np.percentile(d[ism],95)),float(d[ism].max())],'other_corner_angle_p95_max_deg':[float(np.percentile(d[~ism],95)),float(d[~ism].max())]}
 reports=[]
 for st,(Z,ss,cc0,ext0,w0)in zip(states,base):
  state(st);z=R.native(face,True);X=R.tree(z);assert all(np.array_equal(a,b)for a,b in zip(Z,z))and R.nonincident(X,T)==ss;R.witness_equal(w0,R.witnesses({F:z},{F:X},c),np.arange(len(T)),c['replay_tol_m'])
  assert all(set(X.overlap(refs[n]))==cc0[n]for n in cc0 if n not in allsrc);rows={}
  for s,(sc,co)in eyes.items():
   q=plans[s];pairs=set(X.overlap(tr[s]));v={(int(i),int(q['source_role'][j]),int(q['source_parent'][j]))for i,j in pairs};assert v==ext0[s],('mapped true exterior contact drift',st,s,sorted(v-ext0[s])[:10],sorted(ext0[s]-v)[:10])
   prev={(int(i),k,int(j))for k,o in enumerate((sc,co))for i,j in cc0[o.name]};rows[s]={'mapped_exterior_pairs':len(v),'old_full_role_pairs':len(prev),'removed_buried_record_pairs':len(prev-v),'old_full_to_exterior_new_pairs':len(v-prev)}
  reports.append({'state':st,'self_pairs':len(ss),'exterior_contact':rows})
 state({})
 # Retained originals are hidden diagnostics only; exact geometry and data
 # remain in their native role objects and older archived scenes.
 for s,q in plans.items():
  vals={k:v for k,v in q.items()if isinstance(v,np.ndarray)};np.savez_compressed(c['map_prefix']+'-'+s+'.private.npz',**vals,**q['fields'])
 return {'decision':'PASS','active_role_names':[o.name for o in new.values()],'inactive_record_names':sorted(allsrc),'seam':seam_report,'reports':reports,'mapping':'source_role 0 old sclera true exterior,1 old corneal FRONT; exact source_parent, exact source vertex/loop UV and D41 fields'}
