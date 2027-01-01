"""Native, reversible scalp hair absorption study on unchanged strand geometry.

A prior physical Hair BSDF remains literally connected at study strength zero.
A separate Chiang melanin/absorption closure uses model-native ordered curve
families, metric strand-root growth and existing correlated tone attributes.
No reference colors, camera vectors, glint painting, radius/host/shape edits or
facial-material changes. Private family array and physical-artistic parameters
are supplied separately by the caller.
"""
import bpy,sys,numpy as np,hashlib
from pathlib import Path
for p in Path(__file__).resolve().parents:
    for base in (p/'repo/tools',p):
        q=base/'day-4-2/surface'
        if (q/'surface_transport_d42.py').is_file():
            sys.path.insert(0,str(q));sys.path.insert(0,str(base/'day-4-4/surface'));break
    else:continue
    break
else:raise RuntimeError('Missing generic Surface helpers')
import surface_transport_d42 as Q
import surface_d44 as H
M=H.M
CTRL='D52 | Physical strand absorption / 0 = inherited hair'
NAME='D52 | Rooted optical lock pigment • melanin'
ROLE='Scalp • strand groom'
FAMILY='D52_OpticalFamily'
FIELDS=('D52_OpticalRootMelanin','D52_OpticalMidMelanin','D52_OpticalTipMelanin','D52_OpticalArcLength','D52_OpticalRootHold','D52_OpticalRootFade','D52_OpticalRedness')
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def _array(a):
    keys={'FLOAT':('value',1,np.float32),'INT':('value',1,np.int32),'FLOAT_VECTOR':('vector',3,np.float32),'BOOLEAN':('value',1,np.bool_)}
    p,n,dt=keys[a.data_type];v=np.empty(len(a.data)*n,dt);a.data.foreach_get(p,v);return v.reshape(-1,n)if n>1 else v
def _signature(o):
    m=o.data
    return {'array':{a.name:(a.domain,a.data_type,digest(_array(a)))for a in m.attributes},'curve_points':tuple((q.first_point_index,q.points_length)for q in m.curves),'xform':np.asarray(o.matrix_world,dtype=np.float64).tobytes().hex(),'vis':Q.vis(o),'material':tuple((s.link,s.material.name)for s in o.material_slots)}
def _cfg(c):
    p=dict(c)
    keys={'amount','root_melanin_by_family','mid_melanin_by_family','tip_lightening_by_family','tone_spread_by_family','root_hold_m_by_family','root_fade_m_by_family','redness_by_family','longitudinal_roughness','radial_roughness','coat','random_roughness','tip_start','ior'}
    assert set(p)==keys,set(p)^keys
    for k in keys:
        if k.endswith('_by_family'):
            p[k]=np.asarray(p[k],float);assert p[k].shape==(5,) and np.isfinite(p[k]).all()
        else:p[k]=float(p[k]);assert np.isfinite(p[k])
    for k in ('root_melanin_by_family','mid_melanin_by_family'):assert np.all((p[k]>=.04)&(p[k]<=.9))
    assert np.all(p['root_melanin_by_family']>p['mid_melanin_by_family']+.08)
    assert np.all((p['tip_lightening_by_family']>=0)&(p['tip_lightening_by_family']<=.16))
    assert np.all((p['tone_spread_by_family']>=0)&(p['tone_spread_by_family']<=.24))
    assert np.all((p['root_hold_m_by_family']>=.008)&(p['root_hold_m_by_family']<=.045))
    assert np.all((p['root_fade_m_by_family']>p['root_hold_m_by_family']+.008)&(p['root_fade_m_by_family']<=.095))
    assert np.all((p['redness_by_family']>=0)&(p['redness_by_family']<=.35))
    assert 0<=p['amount']<=1 and .18<=p['longitudinal_roughness']<=.55 and .24<=p['radial_roughness']<=.6 and .0<=p['coat']<=.18 and 0<=p['random_roughness']<=.12 and .5<=p['tip_start']<=.85 and 1.49<=p['ior']<=1.59
    return p
def _fields(o,group,p):
    m=o.data;n=len(m.curves)
    group=np.asarray(group,np.int32);assert group.shape==(n,) and set(np.unique(group))=={0,1,2,3,4}
    assert not any(x in m.attributes for x in (FAMILY,*FIELDS))
    P=_array(m.attributes['position']);cnt=np.asarray([q.points_length for q in m.curves]);start=np.asarray([q.first_point_index for q in m.curves]);assert np.array_equal(start,np.r_[0,np.cumsum(cnt)[:-1]]) and cnt.sum()==len(P)
    # Metric actual curve length, strictly derived from this native model.
    arc=np.linalg.norm(np.diff(P.astype(np.float64),axis=0),axis=1);arc[np.cumsum(cnt)[:-1]-1]=0;length=np.add.reduceat(np.r_[arc,0.],start)
    old=_array(m.attributes['d34_lock_tone']);old2=_array(m.attributes['d210_lock_tone'])
    assert old.shape==old2.shape==(n,) and np.isfinite(old).all() and np.isfinite(old2).all()
    # Correlated old family signal and bounded fine within-family variation,
    # no camera positions, reference sampling or individual image values.
    t=np.clip((old-.20)/.60,0,1);t=t*t*(3-2*t);t=(1-.1)*t+.1*old2
    jitter=(.5-t)*p['tone_spread_by_family'][group]
    mid=np.clip(p['mid_melanin_by_family'][group]+jitter,.045,.86)
    root=np.clip(p['root_melanin_by_family'][group]+.25*jitter,.06,.93)
    tip=np.clip(mid-p['tip_lightening_by_family'][group],.04,.86)
    hold=p['root_hold_m_by_family'][group];fade=p['root_fade_m_by_family'][group]
    assert np.all(length>fade) and np.all(root>mid) and np.all(mid>=tip)
    redness=p['redness_by_family'][group]
    fields=dict(zip(FIELDS,(root,mid,tip,length,hold,fade,redness)))
    return group,{k:np.asarray(v,np.float32)for k,v in fields.items()}
def _material(prior,p):
    assert bpy.data.materials.get(NAME) is None
    mat=prior.copy();mat.name=NAME;assert mat.name==NAME
    t=mat.node_tree;g=M.G(t);m=g.m;mp=g.map
    out=next(n for n in t.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output);sink=out.inputs['Surface'];assert len(sink.links)==1;old=sink.links[0].from_socket;assert old.node.type=='BSDF_HAIR_PRINCIPLED'
    hi=next(n for n in t.nodes if n.type=='HAIR_INFO');u=hi.outputs['Intercept'];rnd=hi.outputs['Random']
    attrs={k:g.attr(k)for k in FIELDS}
    root,mid,tip,length,hold,fade,redness=(attrs[k]for k in FIELDS)
    metric=m('MULTIPLY',u,length,label='Metric arc length along actual native fiber')
    a=mp(metric,hold,fade,0.,1.,'Natural root growth transition, no hard dye band')
    b=mp(u,p['tip_start'],1.,0.,1.,'Subtle gradual tip lightening')
    def mix(a,b,f,label):return m('ADD',m('MULTIPLY',a,m('SUBTRACT',1.,f)),m('MULTIPLY',b,f),label)
    mel=mix(mix(root,mid,a,'Root to actual lock absorption'),tip,b,'Progressive shaft and tip melanin')
    hair=g.N('ShaderNodeBsdfHairPrincipled','Chiang physical strand absorption, actual curve tangent');hair.model='CHIANG';hair.parametrization='MELANIN'
    g.I(hair,{'Melanin':mel,'Melanin Redness':redness,'Tint':(1,1,1,1),'Roughness':p['longitudinal_roughness'],'Radial Roughness':p['radial_roughness'],'Coat':p['coat'],'IOR':p['ior'],'Offset':old.node.inputs['Offset'].default_value,'Random Color':0.,'Random Roughness':p['random_roughness'],'Random':rnd})
    dose=g.N('ShaderNodeValue',CTRL);dose.name=CTRL;dose.outputs[0].default_value=p['amount']
    alternate=H._mix_shader(g,dose.outputs[0],old,hair.outputs['BSDF'],'Exact inherited hair at zero; independent optical closure')
    t.links.remove(sink.links[0]);t.links.new(alternate,sink);g.layout(out)
    return mat
def set_absorption(amount):
    assert 0<=amount<=1
    bpy.data.materials[NAME].node_tree.nodes[CTRL].outputs[0].default_value=float(amount)
def apply_hair_optics(scene,prefix='D52',config=None,family=None):
    assert prefix=='D52'and scene.name.startswith('38 |')
    p=_cfg(config);Q.switch(scene)
    o=scene.objects[prefix+' | '+ROLE];assert o.type=='CURVES'and o.data.users==1 and len(o.users_scene)==1 and o.users_scene[0]==scene
    assert len(o.material_slots)==1 and o.material_slots[0].link=='DATA' and o.material_slots[0].material.name=='D311 | Rooted dimensional strand pigment'
    assert len(o.modifiers)==0
    old=Q.legacy_graphs();s0={x.name:_signature(x)for x in scene.objects if x.type=='CURVES'}
    me0=Q.signatures(scene,prefix+' | ')
    group,fields=_fields(o,family,p);m=o.data;active=m.attributes.active_index
    a=m.attributes.new(FAMILY,'INT','CURVE');a.data.foreach_set('value',group)
    for k,x in fields.items():
        a=m.attributes.new(k,'FLOAT','CURVE');a.data.foreach_set('value',x);assert np.array_equal(_array(a),x),k
    m.attributes.active_index=active
    prior=o.material_slots[0].material;new=_material(prior,p);o.material_slots[0].material=new
    after=_signature(o);base=s0[o.name]
    assert all(after[k]==v for k,v in base.items()if k not in ('array','material'))
    assert all(after['array'][k]==v for k,v in base['array'].items())
    assert all(_signature(x)==s0[x.name]for x in scene.objects if x.type=='CURVES'and x!=o)
    assert Q.signatures(scene,prefix+' | ')==me0
    fresh=Q.legacy_graphs();assert all(fresh[k][n]==d for k in old for n,d in old[k].items())
    summary={}
    for i in range(5):
        q=group==i
        summary[str(i)]={'curves':int(q.sum()),'fields_quantiles':{k:np.percentile(x[q],[0,10,50,90,100]).tolist()for k,x in fields.items()}}
    return {'family_sha256':digest(group),'curve_count':len(group),'new_fields':list(fields),'all_original_curve_data_exact':True,'all_other_meshes_curves_materials_exact':True,'old_graph_exact':True,'optical_closure':NAME,'rollback':CTRL,'families':summary,'config':{k:v.tolist()if isinstance(v,np.ndarray)else v for k,v in p.items()}}
