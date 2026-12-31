import bpy,numpy as np
OLD='D41 | Opaque ocular envelope • optical approximation'
NEW='D46 | Opaque ocular envelope - N2 tissue study'
DOSE='D46 | Iris tissue density / 0 = accepted opaque eye'
FIELDS=('D41_EyeCoord','D41_IrisRadius','D41_PupilRadius','D41_Anterior')

def apply_eye_preset(scene,prefix='D46',config=None):
 assert prefix=='D46' and scene.name.startswith('33 |')
 p=dict(config);assert set(p)=={'amount','retention_rgb'};amt=float(p['amount']);ret=tuple(float(x)for x in p['retention_rgb']);assert len(ret)==3 and np.isfinite([amt,*ret]).all() and 0<=amt<=1 and all(.55<=v<=1 for v in ret)
 old=bpy.data.materials[OLD];assert bpy.data.materials.get(NEW) is None
 objs=[]
 for side in ('R','L'):
  sc,co,ir,pu=(scene.objects[prefix+' | '+r+' '+side]for r in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle'))
  for o in (sc,co,ir,pu):assert o.type=='MESH' and o.data.users==1 and len(o.users_scene)==1 and o.users_scene[0]==scene
  assert len(sc.material_slots)==1 and len(co.material_slots)==3 and len(ir.material_slots)==len(pu.material_slots)==1
  assert sc.material_slots[0].link==co.material_slots[0].link=='OBJECT' and sc.material_slots[0].material==co.material_slots[0].material==old
  assert not sc.hide_render and not co.hide_render and ir.hide_render and pu.hide_render
  assert all(s.material!=old for s in (co.material_slots[1],co.material_slots[2],ir.material_slots[0],pu.material_slots[0]))
  tag=co.data.attributes['D28_OpticalBoundary'];assert tag.domain=='FACE' and tag.data_type=='INT' and np.array_equal(np.asarray([x.value for x in tag.data]),np.asarray([q.material_index for q in co.data.polygons]))
  for o in (sc,co):
   assert all(o.data.attributes.get(k) is not None and o.data.attributes[k].domain=='POINT' for k in FIELDS)
   objs.append(o)
 new=old.copy();new.name=NEW;assert new.name==NEW and new.node_tree!=old.node_tree;t=new.node_tree
 def node(label):
  q=[n for n in t.nodes if n.label==label];assert len(q)==1,(label,len(q));return q[0]
 iris=node('Native iris tissue body');inner=node('Soft annular tissue depth cue (not painted shadow)');join=node('Continuous sclera / iris pigment without transmitting boundary');pupil=node('Opaque dark pupil approximation, no emission');bs=node('Single opaque curved ocular dielectric (no literal refraction)')
 assert all(n.type=='MIX_RGB' for n in (iris,inner,join,pupil)) and bs.type=='BSDF_PRINCIPLED'
 assert inner.inputs[1].links[0].from_node==iris and join.inputs[2].links[0].from_node==inner and pupil.inputs[1].links[0].from_node==join and bs.inputs['Base Color'].links[0].from_node==pupil
 assert not iris.inputs[1].is_linked and not iris.inputs[2].is_linked and not inner.inputs[2].is_linked and not pupil.inputs[2].is_linked
 floor=np.min(np.array([tuple(n.default_value)[:3]for n in (iris.inputs[1],iris.inputs[2],inner.inputs[2])]),axis=0)*np.array(ret)
 pup=np.array(tuple(pupil.inputs[2].default_value)[:3]);assert np.min(floor/np.maximum(pup,1e-8))>=4.5
 control=t.nodes.new('ShaderNodeValue');control.name=DOSE;control.label=DOSE;control.outputs[0].default_value=amt
 film=t.nodes.new('ShaderNodeMixRGB');film.name='D46 iris-body selective absorption';film.label='Relative iris tissue absorption, exact original footprint';film.blend_type='MULTIPLY';film.use_clamp=False;film.inputs[2].default_value=(*ret,1.)
 control.location=(inner.location.x,inner.location.y-260);film.location=(join.location.x-240,join.location.y-175)
 t.links.new(control.outputs[0],film.inputs[0]);t.links.new(inner.outputs[0],film.inputs[1]);t.links.remove(join.inputs[2].links[0]);t.links.new(film.outputs[0],join.inputs[2])
 for o in objs:
  fallback=list(o.data.materials);slots=[(s.link,s.material)for s in o.material_slots];o.material_slots[0].material=new;assert list(o.data.materials)==fallback and [(s.link,s.material)for s in o.material_slots[1:]]==slots[1:]
 return {'material':new.name,'amount':amt,'retention_rgb':ret,'minimum_linear_iris_to_pupil_channel':float(np.min(floor/np.maximum(pup,1e-8))),'changed_old_links':1,'geometry_fields_slots_interior':'unchanged; only active slot0 COW','approximation':'same opaque dielectric, actual glints and pupil/sclera/iris mask exact; no refraction or calibrated hue'}

def set_iris_density(value):
 assert 0<=value<=1;bpy.data.materials[NEW].node_tree.nodes[DOSE].outputs[0].default_value=float(value)
