"""External orbital particulate film on native upper lid. Generic optical approximation; no source pixels, ray/lighting pigment, iris or geometry edits."""
import bpy,sys,numpy as np
from pathlib import Path
for p in Path(__file__).resolve().parents:
    for base in (p/'repo/tools',p):
        q=base/'day-4-8/surface'
        if (q/'surface_d48.py').is_file():sys.path.insert(0,str(q));sys.path.insert(0,str(base/'day-4-2/surface'));break
    else:continue
    break
else:raise RuntimeError('Missing generic Surface helpers')
import surface_d48 as S
import surface_transport_d42 as Q
H=S.H;M=S.M
CTRL='D51 | Orbital particulate film / 0 = inherited look'
SKIN='D51 | External orbital film over inherited tissue'
GROUPS={'skin':SKIN,'vermilion':'D51 | Inherited vermilion tissue','crease':'D51 | Inherited crease tissue'}
def _cfg(c):
    p=dict(c);keys={'amount','inner_fade_m','rise_m','core_end_m','outer_fade_m','lower_exclusion_m','outer_bias','coverage','transmission_rgb','scatter_rgb','roughness','spec_level'};assert set(p)==keys,set(p)^keys
    for k in keys-{'transmission_rgb','scatter_rgb'}:p[k]=float(p[k]);assert np.isfinite(p[k]),k
    for k in ('transmission_rgb','scatter_rgb'):p[k]=tuple(float(v)for v in p[k]);assert len(p[k])==3 and np.isfinite(p[k]).all()
    assert 0<=p['amount']<=1 and 0<=p['outer_bias']<=1 and 0<=p['coverage']<=.9 and .0005<=p['inner_fade_m']<p['rise_m']<p['core_end_m']<p['outer_fade_m']<=.016 and .003<=p['lower_exclusion_m']<=.008
    assert all(.45<=x<=.98 for x in p['transmission_rgb']) and all(.04<=x<=.6 for x in p['scatter_rgb']) and .5<=p['roughness']<=.78 and .2<=p['spec_level']<=.5
    return p
def _src(s):
    if s.is_linked:assert len(s.links)==1;return s.links[0].from_socket
    try:return tuple(s.default_value)
    except TypeError:return s.default_value
def _mask_values(o,p):
    def vals(k):a=o.data.attributes[k];assert a.domain=='POINT' and a.data_type=='FLOAT';return np.array([z.value for z in a.data])
    def smooth(x,lo,hi):v=np.clip((x-lo)/(hi-lo),0,1);return v*v*(3-2*v)
    u=vals('D311_UpperD');l=vals('D311_LowerD');a=vals('D311_LinerT');g=vals(S.FIELD)
    mask=smooth(u,p['inner_fade_m'],p['rise_m'])*(1-smooth(u,p['core_end_m'],p['outer_fade_m']))*smooth(l,0,p['lower_exclusion_m'])*(p['outer_bias']+(1-p['outer_bias'])*np.clip(a,0,1))*g*p['coverage']
    if o.name.endswith(H.FACE):assert np.max(mask[list(S._protected(o))])==0
    else:assert np.max(mask)==0
    return {'nonzero':int((mask>0).sum()),'strong_gt_0_2':int((mask>.2).sum()),'max':float(mask.max())}
def _modify(t,p):
    g=M.G(t);m=g.m;v=g.v;mp=g.map
    def attr(k):ns=[n for n in t.nodes if n.type=='ATTRIBUTE' and n.attribute_name==k];assert len(ns)==1,(k,len(ns));return ns[0].outputs['Fac']
    C=next(n for n in t.nodes if n.type=='GROUP').outputs;U=attr('D311_UpperD');L=attr('D311_LowerD');along=attr('D311_LinerT');safe=attr(S.FIELD)
    control=g.N('ShaderNodeValue',CTRL);control.name=CTRL;control.outputs[0].default_value=p['amount']
    rise=mp(U,p['inner_fade_m'],p['rise_m'],0,1,'External skin only, preserve inherited lash edge');fade=mp(U,p['core_end_m'],p['outer_fade_m'],1,0,'Soft orbital film fade toward brow');lower=mp(L,0,p['lower_exclusion_m'],0,1,'Preserve lower lid and canthi');outer=m('ADD',p['outer_bias'],m('MULTIPLY',m('MINIMUM',m('MAXIMUM',along,0),1),1-p['outer_bias']))
    cov=m('MULTIPLY',m('MULTIPLY',m('MULTIPLY',rise,fade),m('MULTIPLY',lower,outer)),m('MULTIPLY',safe,m('MULTIPLY',p['coverage'],m('MULTIPLY',control.outputs[0],m('MULTIPLY',C['makeup'],C['shadow'])))),label='Independent exterior orbital film; makeup0 exact bypass')
    tr=np.square(p['transmission_rgb']);scatter=np.asarray(p['scatter_rgb']);returned=tuple(((1-tr)*scatter).tolist());tr=tuple(tr.tolist());mt=float(np.mean(tr))
    def filtered(color):return v('ADD',v('MULTIPLY',color,tr),returned,'Energy-bounded double-pass attenuated substrate + pigment return')
    go=next(n for n in t.nodes if n.type=='GROUP_OUTPUT');old=_src(go.inputs['BSDF']);pig=_src(go.inputs['Pigment']);rough=_src(go.inputs['Roughness']);mask=_src(go.inputs['Makeup mask']);memo={};clones=[]
    def rebuild(sock):
        n=sock.node
        if n.name in memo:return memo[n.name]
        if n.type=='BSDF_PRINCIPLED':
            bs=H._clone_principled(g,n,'Matte particulate film over same native tissue')
            for k,z in [('Base Color',filtered(_src(n.inputs['Base Color']))),('Roughness',p['roughness']),('Specular IOR Level',p['spec_level']),('Subsurface Weight',m('MULTIPLY',_src(n.inputs['Subsurface Weight']),mt))]:S._replace(t,bs.inputs[k],z)
            memo[n.name]=bs.outputs[0];clones.append([n.name,bs.name])
        else:
            assert n.type=='MIX_SHADER';memo[n.name]=H._mix_shader(g,_src(n.inputs[0]),rebuild(_src(n.inputs[1])),rebuild(_src(n.inputs[2])),'Retain inherited complexion and powder selection')
        return memo[n.name]
    alt=rebuild(old);assert len(clones)==4
    S._replace(t,go.inputs['BSDF'],H._mix_shader(g,cov,old,alt,'Zero exact old tissue; spatial particulate coverage'))
    S._replace(t,go.inputs['Pigment'],g.mix(cov,pig,filtered(pig),'Actual selected film pigment representation'))
    S._replace(t,go.inputs['Roughness'],m('ADD',m('MULTIPLY',rough,m('SUBTRACT',1,cov)),m('MULTIPLY',cov,p['roughness'])))
    S._replace(t,go.inputs['Makeup mask'],m('MAXIMUM',mask,cov));g.layout(go)
    return {'clones':clones,'retained':'all old closures/inputs and makeup controls; film modifies only base color, roughness, specular level and SSS weight proportional to transmission; all normals and other BSDF inputs exact','double_pass_transmittance':tr,'pigment_scatter':p['scatter_rgb'],'coverage_guard':'native exterior upper distance, true protected rim and lip safety, no lower film or iris','rollback':CTRL}
def apply_surface(scene,prefix='D51',config=None):
    assert prefix=='D51' and scene.name.startswith('37 |');p=_cfg(config);Q.switch(scene);before=Q.legacy_graphs();sig0=Q.signatures(scene,prefix+' | ')
    oldctrl=bpy.data.node_groups['D48 | Makeup and tissue controls'];ctrl=H._copy_group(oldctrl,prefix+' | Makeup and tissue controls')
    groups={r:H._copy_group(bpy.data.node_groups[n],GROUPS[r],ctrl,oldctrl)for r,n in S.NEWGROUP.items()};info=_modify(groups['skin'],p)
    mats={r:H._replace_mat(bpy.data.materials['D48 | layered tissue | '+r],prefix+' | layered tissue | '+r,t)for r,t in groups.items()};roles={}
    for r in H.SKIN_ROLES:
        o=scene.objects.get(prefix+' | '+r)
        if o is None:assert r=='Cranial vault and cervical support';continue
        assert o.type=='MESH' and o.data.users==1 and len(o.users_scene)==1 and o.users_scene[0]==scene
        slots=H.SLOTS if r==H.FACE else ('skin',);assert len(o.material_slots)==len(slots) and all(a.link=='OBJECT' and a.material.name=='D48 | layered tissue | '+k for a,k in zip(o.material_slots,slots))
        roles[r]=_mask_values(o,p);old=list(o.data.materials)
        for a,k in zip(o.material_slots,slots):a.material=mats[k]
        assert old==list(o.data.materials)
    after=Q.legacy_graphs();assert all(after[k][n]==d for k in before for n,d in before[k].items())
    sig1=Q.signatures(scene,prefix+' | ');assert sig0.keys()==sig1.keys()
    for r,d in sig0.items():
        b=sig1[r]
        if r in roles:assert b['slots']['mesh']==d['slots']['mesh'] and all(b[k]==v for k,v in d.items()if k!='slots')
        else:assert b==d,r
    return {'config':p,'roles':roles,'closure':info,'geometry_fields_uv_keys_eyes_exact':True,'old_graphs_exact':True}
def set_film(amount):
    assert 0<=amount<=1;bpy.data.node_groups[SKIN].nodes[CTRL].outputs[0].default_value=float(amount)
