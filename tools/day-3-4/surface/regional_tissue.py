import bpy
import sys
from pathlib import Path
for parent in Path(__file__).resolve().parents:
    for candidate in (parent/'day-3-3/surface', parent/'repo/tools/day-3-3/surface'):
        if (candidate/'surface_d33_m2.py').is_file():
            sys.path.insert(0,str(candidate)); break
    else: continue
    break
import surface_d33_m2 as m2

def _one(t,label):
    n=[n for n in t.nodes if n.label==label]; assert len(n)==1,label;return n[0]
def _source(inp):
    assert len(inp.links)==1;return inp.links[0].from_socket
def _replace(t,inp,source):
    assert len(inp.links)==1;t.links.remove(inp.links[0]);t.links.new(source,inp)
def _regional(t,prefix):
    g=m2.G(t);m=g.m;e=g.ellipse;S=g.map
    P=g.attr(prefix+'_SkinRest','Vector');up=g.attr(prefix+'_UpperD');lo=g.attr(prefix+'_LowerD')
    cheek=m('MAXIMUM',*[e(P,(x,-.041,-.005),(.037,.028,.026),'D34 diffuse malar zone') for x in (-.046,.044)])
    fore=e(P,(0.,-.041,.056),(.050,.034,.033),'D34 forehead region')
    nose=e(P,(0.,-.061,.004),(.020,.025,.025),'D34 sebaceous nose')
    tz=m('MAXIMUM',nose,m('MULTIPLY',fore,.80)); peri=m('MAXIMUM',S(up,.0002,.0068,1.,0.),m('MULTIPLY',S(lo,.0004,.0038,1.,0.),.65))
    mix=_one(t,'Actual vermilion role + feathered border');assert mix.bl_idname=='ShaderNodeMixRGB'
    body=_source(mix.inputs[1]);assert body.node.label=='Thin pink periocular tissue';lip=_source(mix.inputs[0]);skin=m('SUBTRACT',1.,lip)
    broad=g.noise(P,82,2,.56,'D34 broad 12mm complexion domains');meso=g.noise(P,240,2,.57,'D34 4mm local perfusion variation')
    melanin=m('ADD',.17,m('MULTIPLY',broad,.30))
    body=g.mix(melanin,body,(.370,.237,.193,1),'D34 warm-neutral body absorption, no baked shade')
    perfusion=m('MULTIPLY',m('MAXIMUM',m('MULTIPLY',cheek,.24),m('MAXIMUM',m('MULTIPLY',nose,.12),m('MULTIPLY',peri,.08))),m('ADD',.65,m('MULTIPLY',meso,.35)))
    body=g.mix(perfusion,body,(.48,.195,.155,1),'D34 soft regional perfusion, not cosmetic contour')
    body=g.mix(m('MULTIPLY',fore,.13),body,(.40,.28,.244,1),'D34 subtle neutral forehead')
    _replace(t,mix.inputs[1],body)
    def pore(scale,label,lo,hi):
        n=g.N('ShaderNodeTexVoronoi',label);n.feature='F1';n.distance='EUCLIDEAN';g.I(n,{'Vector':P,'Scale':scale,'Randomness':1.});return S(n.outputs['Distance'],lo,hi,1.,0.)
    coarse=pore(2900.,'D34 T-region ~0.34mm pore spacing',.065,.255)
    small=pore(4650.,'D34 cheek ~0.22mm pore spacing',.070,.270)
    pits=m('ADD',m('MULTIPLY',coarse,tz),m('MULTIPLY',small,m('SUBTRACT',1.,tz)))
    pits=m('MULTIPLY',pits,S(g.noise(P,940,2,.56,'D34 irregular pore population'),.25,.78,.26,1.))
    fine=g.noise(P,6900,2,.55,'D34 fine dermal microrelief')
    field=m('SUBTRACT',m('MULTIPLY',fine,.38),m('MULTIPLY',pits,.62))
    field=m('MULTIPLY',field,m('MULTIPLY',m('ADD',.50,m('MULTIPLY',tz,.36)),m('SUBTRACT',1.,m('MULTIPLY',peri,.74))))
    bump=_one(t,'Subtle 24μm native metric bump, no displacement');assert bump.bl_idname=='ShaderNodeBump'
    oldheight=_source(bump.inputs['Height']);amount=m('MULTIPLY',skin,.56)
    height=m('ADD',m('MULTIPLY',oldheight,m('SUBTRACT',1.,amount)),m('MULTIPLY',field,amount));_replace(t,bump.inputs['Height'],height)
    bs=_one(t,'Skin dielectric + shallow regional SSS');assert bs.bl_idname=='ShaderNodeBsdfPrincipled'
    r0=_source(bs.inputs['Roughness']);rough_delta=m('MULTIPLY',skin,m('ADD',m('SUBTRACT',m('MULTIPLY',cheek,.045),m('MULTIPLY',tz,.038)),m('MULTIPLY',peri,.018)))
    rr=m('MINIMUM',m('MAXIMUM',m('ADD',r0,rough_delta),.35),.71);_replace(t,bs.inputs['Roughness'],rr)
    go=next(n for n in t.nodes if n.bl_idname=='NodeGroupOutput');assert _source(go.inputs['Roughness'])==r0;_replace(t,go.inputs['Roughness'],rr)
    s0=_source(bs.inputs['Subsurface Weight']);extra=m('MULTIPLY',skin,m('ADD',m('MULTIPLY',cheek,.017),m('MULTIPLY',peri,.011)))
    _replace(t,bs.inputs['Subsurface Weight'],m('MINIMUM',m('ADD',s0,extra),.18))
    g.layout(go)

def apply_tissue(scene,prefix='D34',config=None,variant='regional'):
    assert scene.name.startswith('20 |') and variant in ('fallback','regional')
    bpy.context.window.scene=scene;bpy.context.view_layer.update()
    oldctrl=bpy.data.node_groups['D33 | Makeup and tissue controls'];assert oldctrl.get('D33_surface_controls')
    selected={k:float(oldctrl.nodes[n].outputs[0].default_value) for k,n in m2.CONTROL_NAMES.items()}
    params=m2._params(selected|dict(config or {}))
    fields=[]
    for suffix in m2.SKIN_ROLES:
        o=scene.objects[prefix+' | '+suffix];assert o.type=='MESH' and len(o.users_scene)==1 and o.users_scene[0]==scene and o.data.users==1
        roles=m2.SLOTS if suffix==m2.FACE else ('skin',)
        assert len(o.material_slots)==len(roles) and all(q.link=='OBJECT' and q.material.name=='D33 | layered tissue | '+k for q,k in zip(o.material_slots,roles))
        fs,stat=m2._fields(o,prefix,suffix==m2.FACE)
        assert all(o.data.attributes.get(prefix+'_'+n) is None for n in fs)
        fields.append((suffix,o,roles,fs,stat))
    ctrl=m2._controls(prefix,params);tree=m2._tissue(prefix,ctrl)
    if variant=='regional':_regional(tree,prefix)
    mats={k:m2._material(prefix,tree,k) for k in m2.SLOTS};out={'variant':variant,'controls':params,'control_group':ctrl.name,'tissue_group':tree.name,'roles':{}}
    for suffix,o,roles,fs,stat in fields:
        before=m2._finger_mesh(o.data);m2._write_fields(o,prefix,fs)
        for i,k in enumerate(roles):o.material_slots[i].material=mats[k]
        assert m2._finger_mesh(o.data)==before
        out['roles'][suffix]={'new_attrs':[prefix+'_'+n for n in fs],'mask_stats':stat}
    return out

def set_makeup(prefix,value):m2.set_makeup(prefix,value)
def set_control(prefix,key,value):m2.set_control(prefix,key,value)
