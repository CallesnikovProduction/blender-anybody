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
MESO='D46 | Microfurrow relief / 0 = prior substrate';FILM='D46 | Outdoor rose powder / 0 = prior makeup';GUARD='D46_MicroSafe'

def _cfg(c):
 c=dict(c);keys={'micro','film','fade_m','distance_m','fore_scale','cheek_scale','follicle_scale','warp_scale','warp_strength','break_scale','edge_from','edge_to','upper_width_m','lower_width_m','upper_cover','lower_cover','cheek_cover','upper_rgb','lower_rgb','cheek_rgb','powder_rough'};assert set(c)==keys
 for k in keys-{'fore_scale','cheek_scale','upper_rgb','lower_rgb','cheek_rgb'}:c[k]=float(c[k]);assert np.isfinite(c[k])
 for k in ('fore_scale','cheek_scale','upper_rgb','lower_rgb','cheek_rgb'):c[k]=tuple(float(x)for x in c[k]);assert np.isfinite(c[k]).all()
 assert 0<=c['micro']<=1 and 0<=c['film']<=1 and .001<=c['fade_m']<=.007 and .00002<=c['distance_m']<=.000065
 assert len(c['fore_scale'])==len(c['cheek_scale'])==3 and all(300<=v<=2500 for k in ('fore_scale','cheek_scale')for v in c[k])
 assert all(len(c[k])==4 and all(0<=v<=1 for v in c[k])for k in ('upper_rgb','lower_rgb','cheek_rgb'))
 assert .003<=c['upper_width_m']<=.014 and .002<=c['lower_width_m']<=.009 and all(0<=c[k]<=1 for k in ('upper_cover','lower_cover','cheek_cover'))
 assert 0<=c['warp_strength']<=.6 and 0<=c['edge_from']<c['edge_to']<=.35 and .45<=c['powder_rough']<=.75
 return c

def _guard(o,p,face):
 m=o.data;assert GUARD not in m.attributes
 a=m.attributes['D311_SkinRest'];assert a.domain=='POINT' and a.data_type=='FLOAT_VECTOR';r=np.empty(len(m.vertices)*3,np.float32);a.data.foreach_get('vector',r);r=r.reshape(-1,3)
 protected=set()
 if face:
  eg={g.index for g in o.vertex_groups if g.name.startswith('E24 ')};assert eg
  protected={v.index for v in m.vertices if any(q.group in eg and q.weight>0 for q in v.groups)}|{i for q in m.polygons if q.material_index!=0 for i in q.vertices};assert protected
  d=M._distance(M._edges(m,r.astype(float)),{i:0. for i in protected},limit=p['fade_m']);x=np.clip(d/p['fade_m'],0,1);x=x*x*(3-2*x);assert np.max(x[list(protected)])==0
 else:x=np.ones(len(m.vertices),float)
 ai=m.attributes.active_index;a=m.attributes.new(GUARD,'FLOAT','POINT');a.data.foreach_set('value',x.astype(np.float32));m.attributes.active_index=ai;m.update()
 return {'n':len(x),'protected':len(protected),'nonzero':int((x>0).sum()),'full':int((x==1).sum())}

def _replace(t,s,v):
 for l in list(s.links):t.links.remove(l)
 if isinstance(v,bpy.types.NodeSocket):t.links.new(v,s)
 else:s.default_value=v

def _modify(t,p):
 g=M.G(t);m=g.m;v=g.v;S=g.map
 def find(label):
  ns=[n for n in t.nodes if n.label==label];assert len(ns)==1,(label,len(ns));return ns[0]
 def attr(name):
  return next(n for n in t.nodes if n.type=='ATTRIBUTE' and n.attribute_name==name)
 def ctl(name,value):
  n=g.N('ShaderNodeValue',name);n.name=name;n.outputs[0].default_value=value;return n.outputs[0]
 qmicro=ctl(MESO,p['micro']);qfilm=ctl(FILM,p['film']);P=attr('D311_SkinRest').outputs['Vector'];C=next(n for n in t.nodes if n.type=='GROUP').outputs
 cheeks=[n.outputs[0]for n in t.nodes if n.label=='Native malar region, broad not contour'];assert len(cheeks)==2
 cheek=m('MAXIMUM',*cheeks);fore=find('Forehead tissue').outputs[0];nose=find('Nose sebaceous T-zone').outputs[0]
 old=find('Skin dielectric + shallow regional SSS');assert old.type=='BSDF_PRINCIPLED';assert old.inputs['Normal'].is_linked and old.inputs['Base Color'].is_linked
 oldnormal=old.inputs['Normal'].links[0].from_socket;oldrough=old.inputs['Roughness'].links[0].from_socket;oldcolor=old.inputs['Base Color'].links[0].from_socket
 n=g.N('ShaderNodeTexNoise','Nonperiodic metric domain warp');g.I(n,{'Vector':P,'Scale':p['warp_scale'],'Detail':2.,'Roughness':.56});warp=v('MULTIPLY',v('SUBTRACT',n.outputs['Color'],(.5,.5,.5)),(p['warp_strength'],)*3)
 def rot(angle):
  n=g.N('ShaderNodeVectorRotate','Mirrored anatomical tissue orientation');n.rotation_type='AXIS_ANGLE';g.I(n,{'Vector':P,'Axis':(0.,1.,0.),'Angle':angle});return n.outputs['Vector']
 def furrow(pos,scale,label):
  q=v('ADD',v('MULTIPLY',pos,scale),warp);n=g.N('ShaderNodeTexVoronoi',label);n.feature='DISTANCE_TO_EDGE';g.I(n,{'Vector':q,'Scale':1.,'Randomness':1.});return S(n.outputs['Distance'],p['edge_from'],p['edge_to'],1.,0.,'Soft shallow furrow cross-section')
 f=furrow(P,p['fore_scale'],'Elongated discontinuous forehead microfurrows');a=furrow(rot(.53),p['cheek_scale'],'Oblique malar microfurrows A');b=furrow(rot(-.53),p['cheek_scale'],'Oblique malar microfurrows B');frac=m('DIVIDE',cheeks[1],m('MAXIMUM',m('ADD',*cheeks),1e-6));ab=m('ADD',m('MULTIPLY',a,m('SUBTRACT',1.,frac)),m('MULTIPLY',b,frac))
 gate=S(g.noise(P,p['break_scale'],2.,.57,'Independent broken-furrow population'),.43,.72,.06,1.)
 network=m('MULTIPLY',gate,m('MAXIMUM',m('MULTIPLY',fore,m('MULTIPLY',f,.82)),m('MULTIPLY',cheek,m('MULTIPLY',ab,.94))))
 q=v('ADD',v('MULTIPLY',P,(p['follicle_scale'],)*3),warp);n=g.N('ShaderNodeTexVoronoi','Localized nonuniform follicular sites');n.feature='F1';n.distance='EUCLIDEAN';g.I(n,{'Vector':q,'Scale':1.,'Randomness':1.});pits=S(n.outputs['Distance'],.07,.27,1.,0.);pits=m('MULTIPLY',m('MULTIPLY',nose,pits),S(g.noise(P,1330.,1.,.51,'Discontinuous follicular population'),.32,.68,.2,.90));height=m('MULTIPLY',m('MAXIMUM',network,pits),-1.)
 safe=g.attr(GUARD);dose=m('MULTIPLY',qmicro,safe);bn=g.N('ShaderNodeBump','New metric furrow/follicle normal, no displacement');g.I(bn,{'Normal':oldnormal,'Strength':m('MULTIPLY',dose,C['micro']),'Distance':p['distance_m'],'Height':height})
 oldblush=find('Soft malar rose, no contour');oldlid=find('M2: soft rose-warm eyelid pigment');oldliner=find('Restrained upper-lash edge, no inner aperture mask')
 assert oldcolor.node==oldliner and oldliner.inputs[1].links[0].from_node==oldlid and oldlid.inputs[1].links[0].from_node==oldblush
 raw=oldblush.inputs[1].links[0].from_socket;up=attr('D311_UpperD').outputs['Fac'];lo=attr('D311_LowerD').outputs['Fac']
 u=S(up,.0002,p['upper_width_m'],1.,0.,'Native exterior upper orbital feather');l=S(lo,.0003,p['lower_width_m'],1.,0.,'Native exterior lower orbital feather');l=m('MULTIPLY',l,m('SUBTRACT',1.,m('MULTIPLY',u,.65)))
 upper=m('MULTIPLY',m('MULTIPLY',C['makeup'],C['shadow']),m('MULTIPLY',u,p['upper_cover']));lower=m('MULTIPLY',m('MULTIPLY',C['makeup'],C['shadow']),m('MULTIPLY',l,p['lower_cover']));malar=m('MULTIPLY',m('MULTIPLY',C['makeup'],C['blush']),m('MULTIPLY',cheek,p['cheek_cover']))
 film=g.mix(malar,raw,p['cheek_rgb'],'Porous cosmetic cheek film, not contour');film=g.mix(lower,film,p['lower_rgb'],'Soft lower orbital cosmetic pigment');film=g.mix(upper,film,p['upper_rgb'],'Warm upper orbital cosmetic pigment');film=g.mix(qfilm,oldlid.outputs[0],film,'0 = original cosmetic stack')
 def sock(s):return s.links[0].from_socket if s.is_linked else (tuple(s.default_value) if hasattr(s.default_value,'__len__') else s.default_value)
 pigment=g.mix(sock(oldliner.inputs[0]),film,sock(oldliner.inputs[2]),'Exact inherited lash-edge pigment over film')
 coverage=m('MAXIMUM',malar,m('MAXIMUM',upper,lower));frough=m('MULTIPLY',qfilm,coverage);rough=m('ADD',m('MULTIPLY',oldrough,m('SUBTRACT',1.,frough)),m('MULTIPLY',p['powder_rough'],frough))
 new=H._clone_principled(g,old,'Independent microrelief and thin-film appearance, same tissue dielectric');_replace(t,new.inputs['Base Color'],pigment);_replace(t,new.inputs['Roughness'],rough);_replace(t,new.inputs['Normal'],bn.outputs['Normal'])
 active=m('GREATER_THAN',m('MAXIMUM',dose,m('MULTIPLY',qfilm,C['makeup'])),0.,label='Use exact accepted closure at complete rollback')
 go=next(n for n in t.nodes if n.type=='GROUP_OUTPUT');assert go.inputs['BSDF'].links[0].from_node==old;_replace(t,go.inputs['BSDF'],H._mix_shader(g,active,old.outputs['BSDF'],new.outputs['BSDF'],'Zero exact accepted closure'))
 _replace(t,go.inputs['Pigment'],g.mix(active,oldcolor,pigment,'Actual selected pigment'));_replace(t,go.inputs['Roughness'],m('ADD',m('MULTIPLY',oldrough,m('SUBTRACT',1.,active)),m('MULTIPLY',rough,active)))
 oldmask=go.inputs['Makeup mask'].links[0].from_socket;_replace(t,go.inputs['Makeup mask'],m('MAXIMUM',oldmask,m('MULTIPLY',qfilm,coverage)))
 g.layout(go)
 return {'old':old.name,'new':new.name,'controls':[MESO,FILM],'physical':'same original SSS/IOR/spec/metal/trans; microfurrows+follicles normal only, makeup independent film color/roughness; no ref pixels'}

def apply_surface(scene,prefix='D46',config=None):
 assert prefix=='D46' and scene.name.startswith('33 |');p=_cfg(config);bpy.context.window.scene=scene;bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study'];bpy.context.view_layer.update()
 oldctrl=bpy.data.node_groups[H.CTRNAME];ctrl=H._copy_group(oldctrl,prefix+' | Makeup and tissue controls');base=bpy.data.node_groups[H.BASENAME];oldverm=bpy.data.node_groups[H.VERMNAME]
 skin=H._copy_group(base,prefix+' | Microfurrow and outdoor cosmetic film',ctrl,oldctrl);crease=H._copy_group(base,prefix+' | Accepted crease tissue',ctrl,oldctrl);verm=H._copy_group(oldverm,prefix+' | Vermilion chroma tissue',ctrl,oldctrl);info=_modify(skin,p)
 mats={r:H._replace_mat(bpy.data.materials['D311 | layered tissue | '+r],prefix+' | layered tissue | '+r,t)for r,t in [('skin',skin),('vermilion',verm),('crease',crease)]};roles={}
 for r in H.SKIN_ROLES:
  o=scene.objects.get(prefix+' | '+r)
  if o is None:assert r=='Cranial vault and cervical support';continue
  assert o.type=='MESH' and o.data.users==1 and len(o.users_scene)==1 and o.users_scene[0]==scene
  before=H._old_shape(o);fallback=list(o.data.materials);slots=H.SLOTS if r==H.FACE else ('skin',);assert len(o.material_slots)==len(slots) and all(s.link=='OBJECT' and s.material.name=='D311 | layered tissue | '+k for s,k in zip(o.material_slots,slots));roles[r]=_guard(o,p,r==H.FACE)
  for s,k in zip(o.material_slots,slots):s.material=mats[k]
  assert list(o.data.materials)==fallback and H._old_shape(o)==before
 return {'config':p,'roles':roles,'closure':info,'shape_changed':False,'fallback':'DATA fallback untouched','eyes_lips_crease':'unchanged, lips/crease copied w independent old makeup controls'}

def set_surface(micro,film,makeup):
 assert all(0<=x<=1 for x in (micro,film,makeup));t=bpy.data.node_groups['D46 | Microfurrow and outdoor cosmetic film'];t.nodes[MESO].outputs[0].default_value=float(micro);t.nodes[FILM].outputs[0].default_value=float(film);bpy.data.node_groups['D46 | Makeup and tissue controls'].nodes[H.MAKEUP].outputs[0].default_value=float(makeup)
