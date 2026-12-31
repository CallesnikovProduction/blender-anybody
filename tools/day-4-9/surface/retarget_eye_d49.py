"""Rebind legacy opaque approximation to a redesigned native iris bore.
No geometry edits; preserves optical palette, Fresnel, roughness, pupil and all
old attributes/slots, changing only attribute source names on one local COW.
Use only when Anatomy has created and certified actual new eye-shape geometry.
For a lid-only candidate do not call this module.
"""
import bpy,numpy as np,sys
from pathlib import Path
from mathutils.kdtree import KDTree
for p in Path(__file__).resolve().parents:
 for base in (p/'repo/tools',p):
  q=base/'day-4-1/surface'
  if (q/'eye_d41.py').is_file():sys.path.insert(0,str(q));sys.path.insert(0,str(base/'day-4-2/surface'));break
 else:continue
 break
else:raise RuntimeError('Missing prior native eye helpers')
import eye_d41 as eye
import surface_transport_d42 as Q

def _named_roles(scene,prefix,side):
 return {k:scene.objects[f'{prefix} | {k} {side}'] for k in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle')}

def _raw_attr(obj,key):
 a=obj.data.attributes[key];assert a.domain=='POINT'
 return np.asarray([tuple(q.vector) if a.data_type=='FLOAT_VECTOR' else q.value for q in a.data],dtype=np.float32)

def _all_fields(obj,fs):
 return {k:_raw_attr(obj,k).tobytes() for k in fs}

def _mesh_state(o):
 # Raw topology / UV / normals / all shape keys / local and world transform.
 return (eye._mesh_signature(o),tuple((k.name,Q.keycoords(k).tobytes())for k in (o.data.shape_keys.key_blocks if o.data.shape_keys else ())),Q.vis(o))

def _slot(o):
 return tuple((q.link,q.material.name) for q in o.material_slots)

def _ring_check(scl,cor,fs,fc,con,tol):
 sv,cv=eye._world(scl),eye._world(cor);kd=KDTree(len(sv))
 for i,x in enumerate(sv):kd.insert(x,i)
 kd.balance();V=sorted({v for p in cor.data.polygons if p.material_index==0 for v in p.vertices})
 pairs=[]
 for i in V:
  _,j,d=kd.find(cv[i])
  if d<=tol:pairs.append((i,j))
 assert len(pairs)>=100,('actual corneal FRONT and sclera contact ring must coincide',len(pairs))
 errs={k:max(float(np.linalg.norm(fc[k][i]-fs[k][j])) for i,j in pairs)for k in eye.FIELDS}
 assert max(errs.values())<=2e-6,errs
 # Native limbal ring vs actual iris radial envelope. Report as geometry facts.
 actual=np.array([np.linalg.norm(fc['EyeCoord'][i])-fc['IrisRadius'][i] for i,j in pairs])
 return {'coincident_vertices':len(pairs),'field_error':errs,'limbus_minus_iris_radius_m_percentiles':np.percentile(actual,[0,10,50,90,100]).tolist()}

def apply_eye_registration(scene,prefix='D49',source_scene_index=35,source_prefix='D48',config=None):
 cfg=dict(config or {});assert cfg.get('geometry_certified_by_anatomy') is True
 assert cfg.get('allowed_variant')=='new_native_window_or_bore'
 tol=float(cfg.get('limbus_coincidence_m',1e-7));assert 0<tol<=2e-6
 Q.switch(scene);source=Q.scene(source_scene_index);assert source!=scene
 previous=Q.legacy_graphs();states={};fields={};old_slots={};roles={};report={};pending=[]
 for side in ('R','L'):
  roles[side]=objs=_named_roles(scene,prefix,side);old=_named_roles(source,source_prefix,side)
  for role,o in objs.items():
   assert o.type=='MESH' and len(o.users_scene)==1 and o.users_scene[0]==scene and o.data!=old[role].data and o.data.users==1
   # Shape keys on optical components would require a separately driven field,
   # not one set of static coordinates. Reject rather than break exact rollback.
   assert not o.data.shape_keys or len(o.data.shape_keys.key_blocks)==1
   states[o.name]=_mesh_state(o);old_slots[o.name]=_slot(o)
   fields[o.name]={a.name:Q.attr(a) for a in Q.userattrs(o.data).values()}
  sc,co,ir,pu=(objs[k] for k in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle'))
  assert len(sc.material_slots)==1 and len(co.material_slots)==3
  assert ir.hide_render and pu.hide_render
  assert sc.material_slots[0].material==co.material_slots[0].material==old['Scleral volume'].material_slots[0].material
  assert co.material_slots[1].material==co.material_slots[2].material==ir.material_slots[0].material==pu.material_slots[0].material
  tags=co.data.attributes['D28_OpticalBoundary'];assert tags.domain=='FACE' and tags.data_type=='INT'
  assert np.array_equal(np.array([d.value for d in tags.data]),np.array([p.material_index for p in co.data.polygons]))
  con=eye._bore_contract(ir,sc)
  c,A,n,g,R,P,N=con
  fs=eye._fields(sc,con);fc=eye._fields(co,con,corneal=True)
  ring=_ring_check(sc,co,fs,fc,con,tol)
  # No material-side iris expansion. Actual new iris/pupil determine all fields.
  report[side]={'bore_ring_points':N,'iris_radius_m_percentiles':np.percentile(R,[0,50,100]).tolist(),'pupil_radius_m_percentiles':np.percentile(P,[0,50,100]).tolist(),'ring':ring}
  pending.extend(((sc,fs),(co,fc)))
 mats={o.material_slots[0].material for o,fs in pending};assert len(mats)==1
 old=mats.pop();assert old.node_tree
 new=old.copy();new.name=prefix+' | Opaque ocular envelope • native-bore registration'
 assert new.name==prefix+' | Opaque ocular envelope • native-bore registration'
 names={'D41_'+k:prefix+'_'+k for k in eye.FIELDS};seen=set()
 for n in new.node_tree.nodes:
  if n.bl_idname=='ShaderNodeAttribute' and n.attribute_name in names:
   seen.add(n.attribute_name);n.attribute_name=names[n.attribute_name]
 assert seen==set(names)
 # Copy native Graph and no changes except the attribute binding.
 for o,fs in pending:
  eye._write(o,prefix,fs);o.material_slots[0].material=new
  assert np.array_equal(_raw_attr(o,prefix+'_EyeCoord'),fs['EyeCoord'])
  assert all(np.array_equal(_raw_attr(o,prefix+'_'+k),fs[k])for k in eye.FIELDS)
  assert _slot(o)[1:]==old_slots[o.name][1:]
 for side,objs in roles.items():
  for o in objs.values():
   assert _mesh_state(o)==states[o.name]
   now={a.name:Q.attr(a)for a in Q.userattrs(o.data).values()}
   assert all(now[k]==v for k,v in fields[o.name].items()),o.name
 after=Q.legacy_graphs()
 assert all(after[k]==v for k,v in previous.items()),'Old materials/nodes modified'
 return {'variant':'Registered reduced opaque optical approximation; no literal refraction','geometry_changed':False,'material':new.name,'new_attribute_prefix':prefix,'previous_palette_exact':True,'agrees_actual_new_bore':True,'eyes':report,'warning':'Shape-key-varying eye components are not supported. New candidate must independently pass actual first-hit and RGB views; old color/limbus do not prove physiology.'}
