"""D45 generic paired diffuse-path tissue study. No source pixels, personal marks or light-dependent pigment."""
import bpy,sys,numpy as np
from pathlib import Path
for p in Path(__file__).resolve().parents:
 for q in (p/'repo/tools/day-4-4/surface',p/'day-4-4/surface'):
  if (q/'surface_d44.py').is_file():sys.path.insert(0,str(q));break
 else:continue
 break
else:raise RuntimeError('Missing prior generic Surface helper')
import surface_d44 as H
M=H.M
PREFIX='D45';STUDY='D45 | Tissue architecture / 0 = accepted D311';FIELD='D45_TissueSafe'
OLDCTRL='D311 | Makeup and tissue controls';OLDBASE='D311 | Layered living tissue';OLDVERM='D311 | Vermilion chroma tissue'
FACE=H.FACE;ROLES=H.SKIN_ROLES;SLOTS=H.SLOTS

def params(config):
 p={k:float(v)for k,v in dict(config).items()};assert set(p)=={'amount','fade_m','mel_gain','mel_mid_gain','mel_region','vasc_gain','epi_perf_fraction','dermal_sss','scatter_base','scatter_region','makeup_scatter_atten','scale_min','scale_max','meso_distance_m','meso_strength'} and np.isfinite(list(p.values())).all()
 assert 0<=p['amount']<=1 and .001<=p['fade_m']<=.007 and 0<=p['mel_gain']<=.45 and 0<=p['mel_mid_gain']<=.20 and 0<=p['mel_region']<=.10 and 0<=p['vasc_gain']<=.32 and 0<=p['epi_perf_fraction']<=.7
 assert .25<=p['dermal_sss']<=.60 and .5<=p['scatter_base']<=1 and 0<=p['scatter_region']<=.75 and 0<=p['makeup_scatter_atten']<=.8 and .00055<=p['scale_min']<p['scale_max']<=.0018
 assert .00002<=p['meso_distance_m']<=.00008 and 0<=p['meso_strength']<=1
 return p

def guard(o,p,face):
 m=o.data;assert FIELD not in m.attributes
 a=m.attributes['D311_SkinRest'];assert a.domain=='POINT' and a.data_type=='FLOAT_VECTOR';v=np.empty(len(m.vertices)*3,np.float32);a.data.foreach_get('vector',v);rest=v.reshape(-1,3)
 protected=set()
 if face:
  g={x.index for x in o.vertex_groups if x.name.startswith('E24 ')};assert g
  protected={v.index for v in m.vertices if any(q.group in g and q.weight>0 for q in v.groups)}|{i for q in m.polygons if q.material_index!=0 for i in q.vertices};assert protected
  d=M._distance(M._edges(m,rest.astype(float)),{i:0. for i in protected},limit=p['fade_m']);x=np.clip(d/p['fade_m'],0,1);x=x*x*(3-2*x);assert np.max(x[list(protected)])==0
 else:x=np.ones(len(m.vertices),float)
 ai=m.attributes.active_index;a=m.attributes.new(FIELD,'FLOAT','POINT');a.data.foreach_set('value',x.astype(np.float32));m.attributes.active_index=ai;m.update()
 return {'n':len(x),'protected':len(protected),'nonzero':int((x>0).sum()),'full':int((x==1).sum())}

def replace(t,s,val):
 for l in list(s.links):t.links.remove(l)
 if isinstance(val,bpy.types.NodeSocket):t.links.new(val,s)
 else:s.default_value=val

def branch(t,p):
 g=M.G(t);m=g.m;v=g.v;find=lambda label:next(n for n in t.nodes if n.label==label)
 P=next(n for n in t.nodes if n.type=='ATTRIBUTE' and n.attribute_name=='D311_SkinRest').outputs['Vector'];ctrl=next(n for n in t.nodes if n.type=='GROUP');C=ctrl.outputs
 cheeks=[n.outputs[0]for n in t.nodes if n.label=='Native malar region, broad not contour'];ears=[n.outputs[0]for n in t.nodes if n.label=='Sparse pinna warmth'];assert len(cheeks)==len(ears)==2
 cheek=m('MAXIMUM',*cheeks);ear=m('MAXIMUM',*ears);nose=find('Nose sebaceous T-zone').outputs[0];fore=find('Forehead tissue').outputs[0];chin=find('Chin tissue').outputs[0];peri=m('MAXIMUM',find('Soft upper-lid tissue field').outputs[0],m('MULTIPLY',find('Soft lower-lid tissue field').outputs[0],.85))
 broad=g.noise(P,56.,2,.54,'Broad epidermal optical-depth domains (~18 model-mm)');mid=g.noise(P,150.,2,.56,'Intermediate tissue domains (~6.7 model-mm)')
 mel=m('ADD',m('MULTIPLY',m('SUBTRACT',broad,.5),p['mel_gain']),m('ADD',m('MULTIPLY',m('SUBTRACT',mid,.5),p['mel_mid_gain']),m('MULTIPLY',m('SUBTRACT',fore,m('MULTIPLY',cheek,.35)),p['mel_region'])),label='Relative epidermal absorption, not painted shadow')
 vascular=m('MAXIMUM',cheek,m('MAXIMUM',m('MULTIPLY',nose,.82),m('MAXIMUM',m('MULTIPLY',ear,.92),m('MAXIMUM',m('MULTIPLY',peri,.65),m('MULTIPLY',chin,.42)))))
 perf=m('MULTIPLY',p['vasc_gain'],m('MULTIPLY',m('ADD',.15,m('MULTIPLY',vascular,.85)),m('ADD',.66,m('MULTIPLY',g.noise(P,106.,2,.55,'Nonperiodic dermal vascular domains, no marks'),.34))),label='Distinct regional dermal optical depth')
 def trans(ml,pf,label):
  q=g.N('ShaderNodeCombineXYZ',label)
  for i,key in enumerate(('X','Y','Z')):
   dep=m('ADD',m('MULTIPLY',ml,(.55,.83,1.05)[i]),m('MULTIPLY',pf,(.06,.86,.54)[i]));g.I(q,{key:m('EXPONENT',m('MULTIPLY',dep,-1.))})
  return q.outputs['Vector']
 verm=find('Actual vermilion role + feathered border');body=verm.inputs[1].links[0].from_socket;assert body.node.label=='Thin pink periocular tissue'
 epibody=v('MULTIPLY',body,trans(mel,m('MULTIPLY',perf,p['epi_perf_fraction']),'Epidermal relative absorption'),'Shape-independent natural epidermal body')
 dermbody=v('MULTIPLY',epibody,trans(0.,m('MULTIPLY',perf,1.-p['epi_perf_fraction']),'Separate relative dermal absorption'),'Distinct underlying vascular tissue')
 replace(t,verm.inputs[1],epibody)
 old=find('Skin dielectric + shallow regional SSS');assert old.inputs['Coat Weight'].default_value==0 and old.inputs['Transmission Weight'].default_value==0
 oldsss=old.inputs['Subsurface Weight'].links[0].from_socket;oldnormal=old.inputs['Normal'].links[0].from_socket;finalpig=old.inputs['Base Color'].links[0].from_socket
 go=next(n for n in t.nodes if n.type=='GROUP_OUTPUT');make=go.inputs['Makeup mask'].links[0].from_socket
 def noise_scaled(q,scale,label):return g.noise(v('MULTIPLY',q,scale),1.,2.,.57,label)
 def rot(angle):
  n=g.N('ShaderNodeVectorRotate','Local generic mirrored tissue orientation');n.rotation_type='AXIS_ANGLE';g.I(n,{'Vector':P,'Axis':(0.,1.,0.),'Angle':angle});return n.outputs['Vector']
 nf=noise_scaled(P,(310.,280.,1260.),'Nonperiodic transverse forehead microfolds')
 nc0=noise_scaled(rot(.58),(390.,350.,1060.),'Cheek oblique microfold field A');nc1=noise_scaled(rot(-.58),(390.,350.,1060.),'Cheek oblique microfold field B')
 def blend(a,b,f):return m('ADD',m('MULTIPLY',a,m('SUBTRACT',1.,f)),m('MULTIPLY',b,f))
 frac=m('DIVIDE',cheeks[1],m('MAXIMUM',m('ADD',cheeks[0],cheeks[1]),1e-6));nc=blend(nc0,nc1,frac)
 np0=noise_scaled(P,(490.,330.,1660.),'Finer periocular surround microfolds');no=g.noise(P,930.,2,.56,'Irregular other-tissue mesosurface')
 h=m('MULTIPLY',m('SUBTRACT',no,.5),.34);h=blend(h,m('MULTIPLY',m('SUBTRACT',nf,.5),.83),fore);h=blend(h,m('MULTIPLY',m('SUBTRACT',nc,.5),.88),cheek);h=blend(h,m('MULTIPLY',m('SUBTRACT',np0,.5),.26),peri)
 bump=g.N('ShaderNodeBump','Soft native metric mesostructure above old pore normal');g.I(bump,{'Height':h,'Normal':oldnormal,'Strength':m('MULTIPLY',C['micro'],p['meso_strength']),'Distance':p['meso_distance_m']})
 derm=H._clone_principled(g,old,'Dermal shallow scattering closure, same dielectric')
 replace(t,old.inputs['Subsurface Weight'],0.);replace(t,old.inputs['Normal'],bump.outputs['Normal'])
 dc=g.mix(make,dermbody,finalpig,'Superficial cosmetic coverage over dermal tissue');replace(t,derm.inputs['Base Color'],dc);replace(t,derm.inputs['Normal'],bump.outputs['Normal']);replace(t,derm.inputs['Subsurface Weight'],p['dermal_sss'])
 scale=m('ADD',p['scale_min'],m('MULTIPLY',vascular,p['scale_max']-p['scale_min']));replace(t,derm.inputs['Subsurface Scale'],scale)
 fac=m('MINIMUM',m('MAXIMUM',m('MULTIPLY',m('DIVIDE',oldsss,p['dermal_sss']),m('MULTIPLY',m('ADD',p['scatter_base'],m('MULTIPLY',vascular,p['scatter_region'])),m('SUBTRACT',1.,m('MULTIPLY',make,p['makeup_scatter_atten'])))),0.),.50,label='Regional dermal fraction, normalized closure weights')
 assert go.inputs['BSDF'].links[0].from_node==old;replace(t,go.inputs['BSDF'],H._mix_shader(g,fac,old.outputs['BSDF'],derm.outputs['BSDF'],'Epidermal direct + dermal scatter, energy-bounded'))
 g.layout(go)
 return {'epidermal':old.name,'dermal':derm.name,'scatter_model':'Convex normalized two-path approximation with local SSS allocation; same prior dielectric IOR/roughness/specular, no calibrated skin spectroscopy','new_color':'Generic absorption fields only; original makeup masks retained','normal':'Directional nonperiodic metric mesostructure over accepted pore normal'}

def apply_tissue(scene,prefix='D45',config=None):
 assert prefix==PREFIX and scene.name.startswith('32 |');p=params(config);bpy.context.window.scene=scene;bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study'];bpy.context.view_layer.update()
 oldctrl=bpy.data.node_groups[OLDCTRL];ctrl=H._copy_group(oldctrl,prefix+' | Makeup and tissue controls');oldbase=bpy.data.node_groups[OLDBASE];oldverm=bpy.data.node_groups[OLDVERM]
 accepted=H._copy_group(oldbase,prefix+' | Accepted tissue rollback and crease',ctrl,oldctrl);verm=H._copy_group(oldverm,prefix+' | Vermilion chroma tissue',ctrl,oldctrl);new=H._copy_group(oldbase,prefix+' | Epidermal dermal tissue study',ctrl,oldctrl);info=branch(new,p)
 mats={r:H._replace_mat(bpy.data.materials['D311 | layered tissue | '+r],prefix+' | layered tissue | '+r,t)for r,t in [('skin',accepted),('vermilion',verm),('crease',accepted)]}
 t=mats['skin'].node_tree;g=M.G(t);old=next(n for n in t.nodes if n.type=='GROUP');out=next(n for n in t.nodes if n.type=='OUTPUT_MATERIAL');n=g.N('ShaderNodeGroup','Independent new diffuse tissue architecture');n.node_tree=new
 for a,b in zip(old.inputs,n.inputs):b.default_value=a.default_value
 c=g.N('ShaderNodeValue',STUDY);c.name=STUDY;c.outputs[0].default_value=p['amount'];f=g.m('MULTIPLY',c.outputs[0],g.attr(FIELD),label='Native protected feature guard')
 assert out.inputs['Surface'].links[0].from_node==old;replace(t,out.inputs['Surface'],H._mix_shader(g,f,old.outputs['BSDF'],n.outputs['BSDF'],'Zero exact accepted closure'));g.layout(out)
 roles={}
 for r in ROLES:
  o=scene.objects.get(prefix+' | '+r)
  if o is None:assert r=='Cranial vault and cervical support';continue
  assert o.type=='MESH' and o.data.users==1 and len(o.users_scene)==1 and o.users_scene[0]==scene
  before=H._old_shape(o);fallback=list(o.data.materials);slots=SLOTS if r==FACE else ('skin',);assert len(o.material_slots)==len(slots) and all(s.link=='OBJECT' and s.material.name=='D311 | layered tissue | '+k for s,k in zip(o.material_slots,slots))
  roles[r]=guard(o,p,r==FACE)
  for s,k in zip(o.material_slots,slots):s.material=mats[k]
  assert list(o.data.materials)==fallback and H._old_shape(o)==before
 return {'config':p,'roles':roles,'closure':info,'rollback':STUDY,'shape_changed':False,'old_lip_crease_semantics':'Exact copied accepted graphs, one independent shared makeup control','fallback':'DATA fallback untouched'}

def set_tissue(value):
 assert 0<=value<=1;bpy.data.materials['D45 | layered tissue | skin'].node_tree.nodes[STUDY].outputs[0].default_value=float(value)
def set_makeup(value):
 assert 0<=value<=1;bpy.data.node_groups['D45 | Makeup and tissue controls'].nodes[H.MAKEUP].outputs[0].default_value=float(value)
