"""Native skin-only convex two-lobe dielectric study.
Copies accepted D311 materials/groups/control once in isolated target scene.
Retains old pigment, makeup mask, native lip/crease graphs, SSS and normal.
No albedo repaint, extra coat, displacement, emission or camera-dependent lobes.
No media or source-derived complexion parameters.
"""
import bpy,sys,numpy as np
from pathlib import Path
for p in Path(__file__).resolve().parents:
    for q in (p/'day-3-3/surface',p/'repo/tools/day-3-3/surface'):
        if (q/'surface_d33_m2.py').is_file():sys.path.insert(0,str(q));break
    else:continue
    break
else:raise RuntimeError('Missing prior generic tissue helper')
import surface_d33_m2 as M
CTRL='D44 | Split-surface response / 0 = accepted D311'
MAKEUP='00 Makeup master / 0 = base tissue'
BASENAME='D311 | Layered living tissue';VERMNAME='D311 | Vermilion chroma tissue';CTRNAME='D311 | Makeup and tissue controls'
SLOTS=('skin','vermilion','crease')
FACE='FaceFit and folded lid margins'
SKIN_ROLES=(FACE,'Cranial vault and cervical support','External pinna R','External pinna L','Bust underside closure')

def _cfg(config):
    p=dict(config)
    keys={'amount','dry_offset','tight_offset','fraction_base','fraction_nose','fraction_malar','fraction_forehead','fade_m','dry_min','dry_max','tight_min','tight_max'}
    assert set(p)==keys
    p={k:float(v) for k,v in p.items()};assert np.isfinite(list(p.values())).all()
    assert 0<=p['amount']<=1 and 0<=p['dry_offset']<=.12 and .10<=p['tight_offset']<=.32
    assert 0<=p['fraction_base']<=.12 and all(0<=p[k]<=.4 for k in ('fraction_nose','fraction_malar','fraction_forehead'))
    assert p['fraction_base']+max(p[k]for k in ('fraction_nose','fraction_malar','fraction_forehead'))<=.5
    assert .001<=p['fade_m']<=.007 and .28<=p['dry_min']<p['dry_max']<=.85 and .16<=p['tight_min']<p['tight_max']<=.65
    return p

def _copy_group(old,name,ctrl=None,oldctrl=None):
    assert bpy.data.node_groups.get(name) is None
    t=old.copy();t.name=name;assert t.name==name
    for n in t.nodes:
        if n.type=='GROUP':
            assert ctrl is not None and n.node_tree==oldctrl
            n.node_tree=ctrl
    return t

def _guard(o,prefix,p,face):
    m=o.data;name=prefix+'_OuterReflectionSafe';assert name not in m.attributes
    a=m.attributes['D311_SkinRest'];assert a.domain=='POINT' and a.data_type=='FLOAT_VECTOR'
    rest=np.empty(len(m.vertices)*3,np.float32);a.data.foreach_get('vector',rest);rest=rest.reshape(-1,3)
    protected=set()
    if face:
        eg={g.index for g in o.vertex_groups if g.name.startswith('E24 ')};assert eg
        protected={v.index for v in m.vertices if any(g.group in eg and g.weight>0 for g in v.groups)}
        protected|={i for q in m.polygons if q.material_index!=0 for i in q.vertices}
        assert protected and len(protected)<len(m.vertices)
        adj=M._edges(m,rest.astype(float));d=M._distance(adj,{i:0. for i in protected},limit=p['fade_m'])
        x=np.clip(d/p['fade_m'],0,1);x=x*x*(3-2*x)
        assert np.max(x[list(protected)])==0.
    else:x=np.ones(len(m.vertices),np.float32)
    ai=m.attributes.active_index; a=m.attributes.new(name,'FLOAT','POINT');a.data.foreach_set('value',x.astype(np.float32));m.attributes.active_index=ai;m.update()
    return {'vertices':len(x),'protected':len(protected),'nonzero':int(np.count_nonzero(x>0)),'full':int(np.count_nonzero(x==1))}

def _old_shape(o):
    m=o.data
    return (tuple(tuple(v.co)for v in m.vertices),tuple(tuple(q.vertices)for q in m.polygons),tuple(q.material_index for q in m.polygons),
            tuple(tuple(x.vector)for x in m.corner_normals),tuple((g.name,g.lock_weight)for g in o.vertex_groups),
            tuple((k.name,k.value,tuple(tuple(q.co)for q in k.data))for k in m.shape_keys.key_blocks) if m.shape_keys else ())

def _same_input(t,s,b):
    assert s.identifier==b.identifier
    if hasattr(s,'default_value'):
        try:b.default_value=s.default_value
        except TypeError:b.default_value=tuple(s.default_value)
    for l in s.links:t.links.new(l.from_socket,b)
def _clone_principled(g,old,label):
    n=g.N('ShaderNodeBsdfPrincipled',label)
    n.distribution=old.distribution;n.subsurface_method=old.subsurface_method
    assert len(n.inputs)==len(old.inputs)
    for a,b in zip(old.inputs,n.inputs):_same_input(g.t,a,b)
    return n
def _mix_shader(g,f,a,b,label):
    n=g.N('ShaderNodeMixShader',label);g.I(n,{0:f,1:a,2:b});return n.outputs[0]
def _split(t,prefix,p):
    g=M.G(t);m=g.m
    find=lambda label:next(n for n in t.nodes if n.label==label)
    old=find('Skin dielectric + shallow regional SSS');assert old.type=='BSDF_PRINCIPLED' and old.inputs['Coat Weight'].default_value==0 and old.inputs['Metallic'].default_value==0
    assert old.inputs['Roughness'].is_linked and old.inputs['Subsurface Weight'].is_linked and old.inputs['Normal'].is_linked
    oldr=old.inputs['Roughness'].links[0].from_socket
    nose=find('Nose sebaceous T-zone').outputs[0];fore=find('Forehead tissue').outputs[0];cheeks=[n.outputs[0]for n in t.nodes if n.label=='Native malar region, broad not contour'];assert len(cheeks)==2
    cheek=m('MAXIMUM',cheeks[0],cheeks[1],label='Existing malar field (not photo contour)')
    r1=m('MINIMUM',m('MAXIMUM',m('ADD',oldr,p['dry_offset']),p['dry_min']),p['dry_max'],label='Broader primary dry tissue lobe')
    r2=m('MINIMUM',m('MAXIMUM',m('SUBTRACT',oldr,p['tight_offset']),p['tight_min']),p['tight_max'],label='Narrower sebaceous outer response')
    fiv=m('MAXIMUM',m('MULTIPLY',nose,p['fraction_nose']),m('MAXIMUM',m('MULTIPLY',cheek,p['fraction_malar']),m('MULTIPLY',fore,p['fraction_forehead'])))
    frac=m('ADD',p['fraction_base'],fiv,label='Convex narrow-lobe fraction (no added energy)')
    dry=_clone_principled(g,old,'Dry primary / identical tissue pigment + normal + scatter')
    tight=_clone_principled(g,old,'Narrow secondary / identical tissue pigment + normal + scatter')
    for n,r in ((dry,r1),(tight,r2)):
        for l in list(n.inputs['Roughness'].links):t.links.remove(l)
        t.links.new(r,n.inputs['Roughness'])
    new=_mix_shader(g,frac,dry.outputs['BSDF'],tight.outputs['BSDF'],'Energy-bounded convex dielectric mixture, normalized weights')
    control=g.N('ShaderNodeValue',CTRL);control.name=CTRL;control.outputs[0].default_value=p['amount']
    guard=g.attr(prefix+'_OuterReflectionSafe');f=m('MULTIPLY',control.outputs[0],guard,label='Exact contact-safe study strength')
    go=next(n for n in t.nodes if n.type=='GROUP_OUTPUT');assert go.inputs['BSDF'].links[0].from_node==old
    dest=go.inputs['BSDF'];t.links.remove(dest.links[0]);t.links.new(_mix_shader(g,f,old.outputs['BSDF'],new,'Zero = exact accepted D311 closure'),dest)
    # Legacy Pigment, Roughness and Makeup mask outputs preserved; no new pigment/normal/SSS parameter.
    g.layout(go)
    return {'old_principled':old.name,'new_principled':[dry.name,tight.name],'rollback':CTRL,'unchanged_inputs':'Pigment, SSS weights/radius/metric scale, normal, IOR, Specular IOR Level, transmission/metallic; only duplicate roughness differs','model':'Convex mixture of physical closures; no additive energy or inferred human reflectance'}

def _replace_mat(old,name,group):
    assert bpy.data.materials.get(name) is None
    m=old.copy();m.name=name;assert m.name==name
    nodes=[n for n in m.node_tree.nodes if n.type=='GROUP'];assert len(nodes)==1
    nodes[0].node_tree=group
    return m

def apply_skin_lobes(scene,prefix='D44',config=None):
    assert prefix=='D44' and scene.name.startswith('31 |');p=_cfg(config)
    bpy.context.window.scene=scene
    bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study'];bpy.context.view_layer.update()
    oldctrl=bpy.data.node_groups[CTRNAME];ctrl=_copy_group(oldctrl,prefix+' | Makeup and tissue controls')
    oldbase=bpy.data.node_groups[BASENAME];oldverm=bpy.data.node_groups[VERMNAME]
    base=_copy_group(oldbase,prefix+' | Layered living tissue • unchanged crease',ctrl,oldctrl)
    verm=_copy_group(oldverm,prefix+' | Vermilion chroma tissue',ctrl,oldctrl)
    skin=_copy_group(oldbase,prefix+' | Layered living tissue • split surface',ctrl,oldctrl)
    info=_split(skin,prefix,p)
    new={}
    for r,t in [('skin',skin),('vermilion',verm),('crease',base)]:
        old=bpy.data.materials['D311 | layered tissue | '+r]
        new[r]=_replace_mat(old,prefix+' | layered tissue | '+r,t)
    out={}
    for role in SKIN_ROLES:
        o=scene.objects.get(prefix+' | '+role)
        if o is None:
            assert role=='Cranial vault and cervical support' # unified engineering carrier
            continue
        assert o.type=='MESH' and o.data.users==1 and len(o.users_scene)==1 and o.users_scene[0]==scene
        old=_old_shape(o);slots=SLOTS if role==FACE else ('skin',);assert len(o.material_slots)==len(slots)
        fallback=list(o.data.materials);assert all(s.link=='OBJECT' and s.material.name=='D311 | layered tissue | '+r for s,r in zip(o.material_slots,slots))
        out[role]=_guard(o,prefix,p,role==FACE)
        for s,r in zip(o.material_slots,slots):s.material=new[r]
        assert list(o.data.materials)==fallback and _old_shape(o)==old
    return {'config':p,'roles':out,'closure':info,'shape_changed':False,'old_lip_crease_semantics':'Copied exact accepted graphs and one new shared makeup control; no lip/crease closure modifications','fallback':'DATA fallback untouched'}

def set_makeup(prefix,value):
    assert prefix=='D44' and 0<=value<=1
    bpy.data.node_groups[prefix+' | Makeup and tissue controls'].nodes[MAKEUP].outputs[0].default_value=float(value)
def set_study(prefix,value):
    assert prefix=='D44' and 0<=value<=1
    bpy.data.node_groups[prefix+' | Layered living tissue • split surface'].nodes[CTRL].outputs[0].default_value=float(value)
