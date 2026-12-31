"""One causal tissue-transport study: regional mean free path, not stronger tint.
Native inherited skin closures retain pigment, roughness, normal, IOR, SSS
weight/radius ratios. A separate exact-zero shader switch activates a different
metric scattering-distance field on existing anatomical regions. No new geometry,
source data, surface noise or lip/eye changes. Generic Blender 4.3.
"""
import bpy,sys,numpy as np
from pathlib import Path
for p in Path(__file__).resolve().parents:
 for base in (p/'repo/tools',p):
  q=base/'day-4-8/surface'
  if (q/'surface_d48.py').is_file():sys.path.insert(0,str(q));sys.path.insert(0,str(base/'day-4-2/surface'));break
 else:continue
 break
else:raise RuntimeError('Missing prior Surface module')
import surface_d48 as S
import surface_transport_d42 as Q
H=S.H;M=S.M
CTRL='D49 | Regional optical path / 0 = inherited tissue'
SKIN='D49 | Regional tissue • metric scattering distance'
GROUPS={'skin':SKIN,'vermilion':'D49 | Inherited vermilion tissue','crease':'D49 | Inherited crease tissue'}
def _cfg(c):
 p=dict(c);keys={'amount','shallow_ratio','deep_ratio','peri_weight','nose_weight','forehead_weight','pinna_weight','malar_weight','chin_weight'}
 assert set(p)==keys,set(p)^keys
 p={k:float(v)for k,v in p.items()};assert np.isfinite(list(p.values())).all()
 assert 0<=p['amount']<=1 and .25<=p['shallow_ratio']<1 and 1<p['deep_ratio']<=1.9
 assert all(0<=p[k]<=1 for k in keys-{'amount','shallow_ratio','deep_ratio'})
 return p

def _src(s):
 if s.is_linked:
  assert len(s.links)==1;return s.links[0].from_socket
 try:return tuple(s.default_value)
 except TypeError:return s.default_value

def _modify(t,p):
 g=M.G(t);m=g.m
 find=lambda label:[n for n in t.nodes if n.label==label]
 def one(label):
  z=find(label);assert len(z)==1,(label,len(z));return z[0].outputs[0]
 def pair(label):
  z=find(label);assert len(z)==2,(label,len(z));return m('MAXIMUM',*(x.outputs[0]for x in z))
 def clamp(x):return m('MINIMUM',m('MAXIMUM',x,0.),1.)
 cheek=pair('Native malar region, broad not contour');ear=pair('Sparse pinna warmth');nose=one('Nose sebaceous T-zone');fore=one('Forehead tissue');chin=one('Chin tissue')
 periorb=m('MAXIMUM',one('Soft upper-lid tissue field'),one('Soft lower-lid tissue field'))
 shallow=clamp(m('MAXIMUM',m('MAXIMUM',m('MULTIPLY',periorb,p['peri_weight']),m('MULTIPLY',ear,p['pinna_weight'])),m('MAXIMUM',m('MULTIPLY',nose,p['nose_weight']),m('MULTIPLY',fore,p['forehead_weight']))))
 deep=clamp(m('MAXIMUM',m('MULTIPLY',cheek,p['malar_weight']),m('MULTIPLY',chin,p['chin_weight'])))
 # Thin backed skin progressively constrains the deeper path; smooth positive
 # weights on inherited anatomical fields, no relation to camera/light.
 deep=m('MULTIPLY',deep,m('SUBTRACT',1.,shallow),label='Deeper soft-tissue transport fades under thin support')
 attr=[n for n in t.nodes if n.type=='ATTRIBUTE' and n.attribute_name==S.FIELD];assert len(attr)==1
 safe=attr[0].outputs['Fac'];control=g.N('ShaderNodeValue',CTRL);control.name=CTRL;control.outputs[0].default_value=p['amount']
 dose=m('MULTIPLY',control.outputs[0],safe,label='Exact native non-wet non-vermilion guard')
 relative=m('ADD',1.,m('MULTIPLY',dose,m('ADD',m('MULTIPLY',shallow,p['shallow_ratio']-1.),m('MULTIPLY',deep,p['deep_ratio']-1.))),label='Regional metric travel distance, not SSS weight')
 out=next(n for n in t.nodes if n.type=='GROUP_OUTPUT');dest=out.inputs['BSDF'];assert len(dest.links)==1
 previous=dest.links[0].from_socket;parts={};scales=[]
 def rebuild(sock):
  n=sock.node
  if n.name in parts:return parts[n.name]
  if n.type=='BSDF_PRINCIPLED':
   assert n.subsurface_method=='RANDOM_WALK'
   v=_src(n.inputs['Subsurface Scale']);assert isinstance(v,float) and .0002<=v<=.0025
   clone=H._clone_principled(g,n,'Same tissue, regional scattering distance')
   S._replace(t,clone.inputs['Subsurface Scale'],m('MULTIPLY',v,relative))
   parts[n.name]=clone.outputs[0]
   scales.append({'original':n.name,'scale_m':v,'radius_ratios':list(n.inputs['Subsurface Radius'].default_value),'method':n.subsurface_method,'new_node':clone.name,'unchanged':'all inputs except Subsurface Scale'})
  else:
   assert n.type=='MIX_SHADER',n.type
   assert n.inputs[1].is_linked and n.inputs[2].is_linked
   parts[n.name]=H._mix_shader(g,_src(n.inputs[0]),rebuild(_src(n.inputs[1])),rebuild(_src(n.inputs[2])),'Exact inherited tissue state, new path')
  return parts[n.name]
 alternate=rebuild(previous);assert len(scales)==4,scales
 act=m('GREATER_THAN',dose,0.,label='True zero returns old complete shader closure')
 S._replace(t,dest,H._mix_shader(g,act,previous,alternate,'Independent path study, exact inherited rollback'))
 g.layout(out)
 return {'scales':scales,'region':'Native existing malar/chin vs thin peri/nose/forehead/pinna; smooth native guard; physically bounded homogenized transport, not measured layer thickness','rollback':CTRL,'only_link_change':'group BSDF output; alternate copies differ in Subsurface Scale only','pigment_rough_normal':'unchanged'}

def apply_skin(scene,prefix='D49',config=None,source_scene_index=35,source_prefix='D48'):
 assert prefix=='D49' and scene.name.startswith('36 |')
 p=_cfg(config);Q.switch(scene);source=Q.scene(source_scene_index);assert source!=scene
 before=Q.legacy_graphs();sig0=Q.signatures(scene,prefix+' | ')
 oldctrl=bpy.data.node_groups['D48 | Makeup and tissue controls'];ctrl=H._copy_group(oldctrl,prefix+' | Makeup and tissue controls')
 old_groups={r:bpy.data.node_groups[n]for r,n in S.NEWGROUP.items()}
 groups={r:H._copy_group(t,GROUPS[r],ctrl,oldctrl)for r,t in old_groups.items()}
 info=_modify(groups['skin'],p)
 mats={r:H._replace_mat(bpy.data.materials['D48 | layered tissue | '+r],prefix+' | layered tissue | '+r,t)for r,t in groups.items()}
 roles={}
 for role in H.SKIN_ROLES:
  o=scene.objects.get(prefix+' | '+role)
  if o is None:assert role=='Cranial vault and cervical support';continue
  assert o.type=='MESH' and o.data.users==1 and len(o.users_scene)==1 and o.users_scene[0]==scene
  slots=H.SLOTS if role==H.FACE else ('skin',)
  assert len(o.material_slots)==len(slots) and all(s.link=='OBJECT' and s.material.name=='D48 | layered tissue | '+k for s,k in zip(o.material_slots,slots))
  fall=list(o.data.materials);a=o.data.attributes[S.FIELD];assert a.domain=='POINT' and a.data_type=='FLOAT'
  for s,k in zip(o.material_slots,slots):s.material=mats[k]
  assert list(o.data.materials)==fall
  roles[role]={'slots':slots,'guard_nonzero':sum(d.value>0 for d in a.data),'guard_protected':sum(d.value==0 for d in a.data)}
 after=Q.legacy_graphs()
 assert all(after[k][n]==d for k in before for n,d in before[k].items()),'Historical graph mutated'
 sig1=Q.signatures(scene,prefix+' | ')
 assert set(sig0)==set(sig1)
 for role,d in sig0.items():
  b=sig1[role]
  if role in roles:
   assert d['slots']['mesh']==b['slots']['mesh']
   assert all(b[k]==v for k,v in d.items()if k!='slots')
  else:assert b==d,role
 return {'config':p,'roles':roles,'closure':info,'all_meshes_preserved':True,'old_graphs_preserved':True,'material_only':'Only scene-local tissue COW; old D48 controls retained, lip/crease semantic copies unchanged, eyes unchanged'}
def set_path(amount):
 assert 0<=amount<=1;bpy.data.node_groups[SKIN].nodes[CTRL].outputs[0].default_value=float(amount)
