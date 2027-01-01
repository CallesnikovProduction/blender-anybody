"""Reversible physical wet/dry epithelium study on existing native vermilion.
Source appearance and pigment stay exact; no camera-position signals, no image
input, no new geometry, no change to crease/skin/eye/groom roles. A water-like
dielectric film approximates local surface wetness, not a measured fluid volume.
Regional parameters supplied separately; resting metric distance derives only
from actual native crease/vermilion boundary.
"""
from __future__ import annotations
import sys, numpy as np, bpy
from pathlib import Path
for parent in Path(__file__).resolve().parents:
    for b in (parent/'repo/tools',parent):
        q=b/'day-4-2/surface';m=b/'day-3-3/surface'
        if (q/'surface_transport_d42.py').is_file() and (m/'surface_d33_m2.py').is_file():
            sys.path.insert(0,str(q));sys.path.insert(0,str(m));break
    else:continue
    break
else:raise RuntimeError('Missing generic Surface helpers')
import surface_transport_d42 as Q
import surface_d33_m2 as M
ROLE='FaceFit and folded lid margins'
FIELD='D53_LipInnerDistance'
CTRL='D53 | Vermilion epithelium / 0 = inherited optics'
MAT='D53 | Layered dry and moist vermilion'
GROUP='D53 | Native vermilion epithelium'
REST='D311_SkinRest'
EDGE='D311_LipD'
def config(c):
    c=dict(c)
    limits={'amount':(0,1),'outer_fade_m':(.001,.004),'moist_hold_m':(.00015,.0012),'moist_fade_m':(.0011,.0032),
            'dry_roughness':(.50,.76),'moist_roughness':(.26,.50),'dry_diffuse_roughness':(.05,.40),
            'moist_diffuse_roughness':(0,.20),'film_weight':(.05,.55),'film_roughness':(.10,.32),'film_ior':(1.31,1.38)}
    assert set(c)==set(limits)
    for k,(a,b) in limits.items():c[k]=float(c[k]);assert np.isfinite(c[k]) and a<=c[k]<=b,(k,c[k])
    assert c['moist_fade_m']>c['moist_hold_m']+.0005 and c['dry_roughness']>c['moist_roughness']+.05
    return c
def field(o,c):
    m=o.data;N=len(m.vertices);assert m.attributes.get(FIELD) is None
    rest=Q.attr(m.attributes[REST]).astype(float);lip=Q.attr(m.attributes[EDGE]).astype(float)
    assert rest.shape==(N,3) and lip.shape==(N,)
    roles=[{int(i)for p in m.polygons if p.material_index==k for i in p.vertices}for k in range(3)]
    outer=roles[0]&roles[1];inner=roles[1]&roles[2]
    assert len(outer)>3 and len(inner)>3 and not(outer&inner) and len(roles[1])>20
    assert np.max(np.abs(lip[sorted(outer)]))<=1e-7
    distance=M._distance(M._edges(m,rest),{i:0. for i in inner},restrict=roles[1],limit=.05)
    assert np.all(distance[sorted(inner)]==0) and np.min(distance[sorted(outer)])>0
    others=set(range(N))-roles[1];assert np.all(distance[sorted(others)]==.05)
    smooth=lambda t: (lambda x:x*x*(3-2*x))(np.clip(t,0.,1.))
    wet=(1-smooth((distance-c['moist_hold_m'])/(c['moist_fade_m']-c['moist_hold_m'])))
    core=smooth(lip/c['outer_fade_m']);weight=core*wet
    assert np.all(weight[sorted(outer)]==0.) and np.all(weight[sorted(others)]==0.) and np.count_nonzero(weight) > len(inner)
    return distance.astype(np.float32),{'vermilion_vertices':len(roles[1]),'outer_boundary_vertices':len(outer),'inner_boundary_vertices':len(inner),'exact_outer_zero':True,'inner_moist_nonzero':int(np.count_nonzero(weight)),'inner_moist_full':int(np.count_nonzero(weight>=.99999)),'outer_feather_m':c['outer_fade_m'],'moist_width_m':c['moist_fade_m']}
def _mix_shader(g,w,a,b,label):
    n=g.N('ShaderNodeMixShader',label);g.I(n,{0:w,1:a,2:b});return n.outputs[0]
def _lerp(g,t,a,b,label):
    m=g.m;return m('ADD',m('MULTIPLY',a,m('SUBTRACT',1.,t)),m('MULTIPLY',b,t),label)
def material(prior,c):
    mat=prior.copy();mat.name=MAT;assert mat.name==MAT
    t=mat.node_tree;g=M.G(t);out=next(n for n in t.nodes if n.type=='OUTPUT_MATERIAL'and n.is_active_output);sink=out.inputs['Surface'];assert len(sink.links)==1
    donor=sink.links[0].from_node;assert donor.type=='GROUP'and donor.inputs['Vermilion role'].default_value==1. and donor.inputs['Crease role'].default_value==0.
    old=sink.links[0].from_socket
    # Old group keeps literal socket/controls at dose zero; the alternate copies
    # only the top response group and continues reading same prior editorial controls.
    tree=donor.node_tree.copy();tree.name=GROUP;assert tree.name==GROUP
    gg=M.G(tree);inner=gg.attr(FIELD)
    wet=gg.map(inner,c['moist_hold_m'],c['moist_fade_m'],1.,0.,'Continuous true inner-closure hydration—not painted shine')
    drywetrough=_lerp(gg,wet,c['dry_roughness'],c['moist_roughness'],'Dry epithelium to moist surface roughness')
    drywetdiff=_lerp(gg,wet,c['dry_diffuse_roughness'],c['moist_diffuse_roughness'],'Dry diffuse scattering versus wet')
    film=gg.m('MULTIPLY',wet,c['film_weight'],'Water-like interface coverage strictly inner tissue')
    # Preserve original pigment, subsurface, specular, normals, bump, and all four
    # existing option-state closures. The film uses their actual geometric carrier.
    # Separate smooth geometric film normal models moisture bridging tiny folds;
    # base keeps the old measured native 36-micron longitudinal relief.
    ng=gg.N('ShaderNodeNewGeometry','Actual native surface normal for thin moisture film').outputs['Normal']
    nodes=[n for n in tree.nodes if n.type=='BSDF_PRINCIPLED'];assert len(nodes)>=1
    for n in nodes:
        assert not n.inputs['Coat Weight'].is_linked and n.inputs['Coat Weight'].default_value==0.
        assert all(n.inputs[k].is_linked for k in ('Base Color','Roughness','Normal','Subsurface Weight'))
        assert n.inputs['Transmission Weight'].default_value==0 and n.inputs['Emission Strength'].default_value==0
        # Base diffuse roughness and roughness are separate microfacet statistics;
        # stripe-free water-like dielectric coat is energy-balanced natively.
        gg.I(n,{'Roughness':drywetrough,'Diffuse Roughness':drywetdiff,'Coat Weight':film,
                'Coat Roughness':c['film_roughness'],'Coat IOR':c['film_ior'],'Coat Normal':ng,'Coat Tint':(1.,1.,1.,1.)})
    alt=g.N('ShaderNodeGroup','Independent vermilion optical response');alt.node_tree=tree
    for p in donor.inputs:
        q=alt.inputs[p.name];assert not p.is_linked;q.default_value=p.default_value
    dose=g.N('ShaderNodeValue',CTRL);dose.name=CTRL;dose.outputs[0].default_value=c['amount']
    outer=g.map(g.attr(EDGE),0.,c['outer_fade_m'],0.,1.,'Exact native outer vermilion boundary rollback')
    fac=g.m('MULTIPLY',dose.outputs[0],outer,'Old closure exact outside true red tissue')
    mixed=_mix_shader(g,fac,old,alt.outputs['BSDF'],'Old optical closure untouched at zero')
    t.links.remove(sink.links[0]);t.links.new(mixed,sink);g.layout(out)
    return mat
def set_epithelium(amount):
    assert 0<=amount<=1;bpy.data.materials[MAT].node_tree.nodes[CTRL].outputs[0].default_value=float(amount)
def apply_epithelium(scene,prefix='D53',config_data=None):
    c=config(config_data);Q.switch(scene);o=scene.objects[prefix+' | '+ROLE]
    assert o.type=='MESH'and o.data.users==1 and len(o.users_scene)==1 and o.users_scene[0]==scene
    assert len(o.material_slots)==3 and all(s.link=='OBJECT' for s in o.material_slots)
    prior=o.material_slots[1].material;assert prior.name.endswith(' | layered tissue | vermilion')
    assert bpy.data.materials.get(MAT) is None and bpy.data.node_groups.get(GROUP) is None
    old=Q.legacy_graphs();a=Q.signatures(scene,prefix+' | ')
    A,stats=field(o,c);m=o.data;idx=m.attributes.active_index
    f=m.attributes.new(FIELD,'FLOAT','POINT');f.data.foreach_set('value',A);m.attributes.active_index=idx
    assert np.array_equal(A,Q.attr(f))
    o.material_slots[1].material=material(prior,c)
    b=Q.signatures(scene,prefix+' | ');assert set(a)==set(b)
    for k in a:
        if k!=ROLE:assert a[k]==b[k],k
    x,y=a[ROLE],b[ROLE]
    assert all(x[k]==y[k]for k in x if k not in ('attrs','slots'))
    assert set(y['attrs'])==set(x['attrs'])|{FIELD} and all(y['attrs'][k]==v for k,v in x['attrs'].items())
    assert x['slots']['mesh']==y['slots']['mesh'] and x['slots']['object'][0]==y['slots']['object'][0] and x['slots']['object'][2]==y['slots']['object'][2]
    now=Q.legacy_graphs();assert all(now[k][n]==v for k in old for n,v in old[k].items())
    return {'new_field':FIELD,'field_sha256':Q.bh(A),'config':c,'mask_stats':stats,
            'all_old_mesh_geometry_shape_keys_normals_slots_except_vermilion_exact':True,'all_prior_materials_groups_exact':True,
            'changed_effective_slot':1,'fallback_mesh_slots_exact':True,'control':CTRL,'prior_material':prior.name,'new_material':MAT,'native_opaque_interface_approximation':True}
