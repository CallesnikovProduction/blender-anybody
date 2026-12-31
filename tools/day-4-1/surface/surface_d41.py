"""D41 living skin: native region/scale separated optical texture hypothesis.
No reference sampling, external textures, displacement or geometry edits.
A separate scene-exclusive D41 copy of accepted D311 is the sole target.
Private tuning parameters supplied by the caller. Blender 4.3.
"""
import bpy,sys,numpy as np
from pathlib import Path
from mathutils.kdtree import KDTree
for p in Path(__file__).resolve().parents:
    for q in (p/'day-3-11/surface',p/'repo/tools/day-3-11/surface'):
        if (q/'surface_d311.py').is_file():sys.path.insert(0,str(q));break
    else:continue
    break
else:raise RuntimeError('Missing accepted D311 Surface module')
import surface_d311 as D311
S=D311.S;m2=S.m2;FIELDS=S.FIELDS;OLD=(*D311.OLD,'D311');VERM=S.VERM
CTRL_NAMES={'master':'00 Living Surface / 0 = exact D311','pigment':'01 Living base pigment','roughness':'02 Regional sebum and tissue roughness','scatter':'03 Regional subsurface','meso':'04 Meso undulation','micro':'05 Pores and fine relief'}

def _params(config):
    p=dict(config);keys={'controls','melanin_offset','melanin_variation','perfusion','rough_tzone','rough_dry','rough_lid','sss_gain','sss_scale_gain','meso_distance_m','micro_distance_m','pore_cheek_per_m','pore_tzone_per_m','regions'};assert set(p)==keys
    p['controls']={k:float(v) for k,v in p['controls'].items()};assert set(p['controls'])==set(CTRL_NAMES) and all(0<=v<=1 for v in p['controls'].values())
    limits={'melanin_offset':(0,.1),'melanin_variation':(0,.25),'perfusion':(0,.28),'rough_tzone':(0,.12),'rough_dry':(0,.07),'rough_lid':(0,.07),'sss_gain':(0,.05),'sss_scale_gain':(0,.0005),'meso_distance_m':(0,.00005),'micro_distance_m':(0,.000045),'pore_cheek_per_m':(1200,3500),'pore_tzone_per_m':(1200,4000)}
    for k,(a,b) in limits.items():
        p[k]=float(p[k]);assert np.isfinite(p[k]) and a<=p[k]<=b,k
    reg=p['regions'];assert set(reg)=={'cheek_left','cheek_right','temple_left','temple_right','forehead','nose','chin','ear_left','ear_right','perioral_radius','neck_z'}
    for k in ('cheek_left','cheek_right','temple_left','temple_right','forehead','nose','chin','ear_left','ear_right'):
        a,b=(np.asarray(q,dtype=float) for q in reg[k]);assert a.shape==b.shape==(3,) and np.isfinite(a).all() and np.isfinite(b).all() and np.all(b>0);reg[k]=(tuple(a),tuple(b))
    reg['perioral_radius']=tuple(float(x) for x in reg['perioral_radius']);assert len(reg['perioral_radius'])==3 and min(reg['perioral_radius'])>0
    reg['neck_z']=tuple(float(x) for x in reg['neck_z']);assert len(reg['neck_z'])==2 and reg['neck_z'][0]<reg['neck_z'][1]
    return p

def _copy_group(old,prefix,ctrl=None,oldctrl=None):
    name=old.name.replace('D311 | ',prefix+' | ',1);assert bpy.data.node_groups.get(name) is None
    t=old.copy();t.name=name;assert t.name==name
    for n in t.nodes:
        if n.type=='GROUP':assert ctrl is not None and n.node_tree==oldctrl;n.node_tree=ctrl
        if n.type=='ATTRIBUTE' and n.attribute_name.startswith('D311_'):
            a=n.attribute_name;n.attribute_name=prefix+a[4:]
            if n.label==a:n.label=n.attribute_name
    return t

def _living_controls(prefix,c):
    t=bpy.data.node_groups.new(prefix+' | Living Surface controls','ShaderNodeTree');out=t.nodes.new('NodeGroupOutput');out.location=(300,0)
    for i,(k,label) in enumerate(CTRL_NAMES.items()):
        t.interface.new_socket(name=k,in_out='OUTPUT',socket_type='NodeSocketFloat');n=t.nodes.new('ShaderNodeValue');n.name=n.label=label;n.outputs[0].default_value=c[k];n.location=(0,-90*i);n.width=260;t.links.new(n.outputs[0],out.inputs[k])
    t['D41_living_surface']=True;return t

def _normal_mix(g,a,b,f,label):
    n=g.N('ShaderNodeMix',label);n.data_type='VECTOR';n.factor_mode='UNIFORM';n.clamp_factor=True
    assert n.inputs[0].identifier=='Factor_Float' and n.inputs[4].identifier=='A_Vector' and n.inputs[5].identifier=='B_Vector'
    g.I(n,{0:f,4:a,5:b});return n.outputs[1]

def _modify_tree(t,prefix,c,p,center):
    g=m2.G(t);m=g.m;v=g.v;mp=g.map;mix=g.mix
    find=lambda label: next(n for n in t.nodes if n.label==label)
    P=next(n for n in t.nodes if n.type=='ATTRIBUTE' and n.attribute_name==prefix+'_SkinRest').outputs['Vector'];xyz=find('Anchored rest coordinate').outputs
    bs=find('Skin dielectric + shallow regional SSS');oldb=find('Subtle 24μm native metric bump, no displacement');vermmix=find('Actual vermilion role + feathered border');gi=next(n for n in t.nodes if n.type=='GROUP_INPUT');go=next(n for n in t.nodes if n.type=='GROUP_OUTPUT')
    L=g.N('ShaderNodeGroup','Independent Living Surface layer controls');L.node_tree=c;C=L.outputs
    f=lambda k:m('MULTIPLY',C['master'],C[k])
    lip=vermmix.inputs[0].links[0].from_socket;crease=gi.outputs['Crease role'];guard=g.attr(prefix+'_ContactSafe');skin=m('MULTIPLY',m('MULTIPLY',m('SUBTRACT',1.,lip),m('SUBTRACT',1.,crease)),guard,label='True skin fraction • native lip / crease / ocular contact excluded')
    # Overlapping anatomical region priors. Rest-coordinate field crosses face/support seams.
    E=lambda q,r,label:g.ellipse(P,q,r,label)
    cheek=m('MAXIMUM',E(*p['regions']['cheek_left'],'Left broad cheek tissue'),E(*p['regions']['cheek_right'],'Right broad cheek tissue'))
    temple=m('MAXIMUM',E(*p['regions']['temple_left'],'Left broad temporal tissue'),E(*p['regions']['temple_right'],'Right broad temporal tissue'))
    forehead=E(*p['regions']['forehead'],'Forehead sebaceous region')
    nose=E(*p['regions']['nose'],'Nasal sebaceous tissue')
    chin=E(*p['regions']['chin'],'Chin tissue')
    around=E(tuple(map(float,center)),p['regions']['perioral_radius'],'Perioral skin • broad not contour')
    neck=mp(xyz['Z'],*p['regions']['neck_z'],1.,0.,'Cervical tissue transition')
    ears=m('MAXIMUM',E(*p['regions']['ear_left'],'Left pinna tissue'),E(*p['regions']['ear_right'],'Right pinna tissue'))
    peri=m('MAXIMUM',find('Soft upper-lid tissue field').outputs[0],m('MULTIPLY',find('Soft lower-lid tissue field').outputs[0],.85))
    tz=m('MAXIMUM',nose,m('MULTIPLY',forehead,.75),label='Sebaceous T-zone')
    # Layer 1: broad synthetic melanin / perfusion optical-depth perturbations, never shadows.
    oldbody=vermmix.inputs[1].links[0];body=oldbody.from_socket;t.links.remove(oldbody)
    assert body.node.label=='Thin pink periocular tissue','Unexpected accepted D311 diffuse chain'
    bn=g.noise(P,72.,2.,.56,'Broad diffuse pigment variation (~14 mm)')
    mm=m('ADD',p['melanin_offset'],m('MULTIPLY',m('SUBTRACT',bn,.5),p['melanin_variation']))
    mm=m('ADD',mm,m('ADD',m('MULTIPLY',temple,.032),m('MULTIPLY',neck,.028)))
    perf=m('MAXIMUM',m('MULTIPLY',cheek,.76),m('MAXIMUM',m('MULTIPLY',nose,.30),m('MAXIMUM',m('MULTIPLY',peri,.22),m('MAXIMUM',m('MULTIPLY',ears,.55),m('MULTIPLY',around,.14)))))
    perf=m('MULTIPLY',m('MULTIPLY',perf,p['perfusion']),m('ADD',.68,m('MULTIPLY',g.noise(P,205.,2,.52,'Regional diffuse perfusion variation'),.32)))
    # Relative RGB absorption only: no calibrated spectral composition/identity claim.
    ch=g.N('ShaderNodeCombineXYZ','Melanin + vascular absorption ratios (non-spectral proxy)')
    for i,k in enumerate(('X','Y','Z')):
        dep=m('ADD',m('MULTIPLY',mm,(.48,.79,1.04)[i]),m('MULTIPLY',perf,(.08,.70,.47)[i]));g.I(ch,{k:m('EXPONENT',m('MULTIPLY',dep,-1.))})
    newbody=v('MULTIPLY',body,ch.outputs['Vector'],'Spatial optical pigment, not baked lighting')
    t.links.new(mix(m('MULTIPLY',m('MULTIPLY',f('pigment'),m('SUBTRACT',1.,crease)),guard),body,newbody,'Independent Living base pigment'),vermmix.inputs[1])
    # Layer 2: independent sebum/tissue roughness. Preserve prior makeup and native lip roughness.
    oldr=bs.inputs['Roughness'].links[0].from_socket;rlinks=list(oldr.links)
    dr=m('ADD',m('MULTIPLY',tz,-p['rough_tzone']),m('ADD',m('MULTIPLY',m('MAXIMUM',m('MULTIPLY',cheek,.45),m('MAXIMUM',temple,neck)),p['rough_dry']),m('MULTIPLY',peri,-p['rough_lid'])))
    dr=m('SUBTRACT',dr,m('MULTIPLY',chin,.012))
    rough=m('MINIMUM',m('MAXIMUM',m('ADD',oldr,dr),.34),.72,label='Regional roughness, physical bounded')
    # Retain exact old roughness at zero (not clamped-through when disabled).
    rf=m('MULTIPLY',skin,f('roughness'));rough_new=m('ADD',m('MULTIPLY',oldr,m('SUBTRACT',1.,rf)),m('MULTIPLY',rough,rf))
    for link in rlinks:
        if link.to_node==bs or link.to_node==go:
            dst=link.to_socket;t.links.remove(link);t.links.new(rough_new,dst)
    # Layer 3: regional subsurface weight/scale only on actual skin; prior color and lip unchanged.
    oldss=bs.inputs['Subsurface Weight'].links[0].from_socket;t.links.remove(bs.inputs['Subsurface Weight'].links[0])
    ssw=m('ADD',.22,m('MAXIMUM',m('MULTIPLY',cheek,.56),m('MAXIMUM',m('MULTIPLY',ears,.78),m('MULTIPLY',nose,.38))))
    sf=m('MULTIPLY',skin,f('scatter'));ss=m('MINIMUM',m('ADD',oldss,m('MULTIPLY',p['sss_gain'],ssw)),.19)
    ssnew=m('ADD',m('MULTIPLY',oldss,m('SUBTRACT',1.,sf)),m('MULTIPLY',ss,sf));t.links.new(ssnew,bs.inputs['Subsurface Weight'])
    assert not bs.inputs['Subsurface Scale'].is_linked;oldsc=float(bs.inputs['Subsurface Scale'].default_value);scaleNew=m('ADD',oldsc,m('MULTIPLY',m('MULTIPLY',p['sss_scale_gain'],ssw),sf));t.links.new(scaleNew,bs.inputs['Subsurface Scale'])
    # Layer 4 and 5: two independent scale normal fields; old D311 lip relief remains downstream.
    outgoing=list(oldb.outputs['Normal'].links)
    region_amp=m('MULTIPLY',m('ADD',.58,m('MULTIPLY',m('MAXIMUM',cheek,forehead),.32)),m('SUBTRACT',1.,m('MULTIPLY',peri,.65)))
    mesoH=m('MULTIPLY',m('SUBTRACT',g.noise(P,270.,2.,.58,'Meso undulations (~3.7 mm)'),.5),region_amp)
    b1=g.N('ShaderNodeBump','Living meso normal only');g.I(b1,{'Height':mesoH,'Distance':p['meso_distance_m'],'Strength':C['meso']})
    def pits(scale,label):
        n=g.N('ShaderNodeTexVoronoi',label);n.feature='F1';n.distance='EUCLIDEAN';g.I(n,{'Vector':P,'Scale':scale,'Randomness':1.});return mp(n.outputs['Distance'],.045,.235,1.,0.,'Soft sparse depressions')
    pc=pits(p['pore_cheek_per_m'],'Cheek/temple pore spacing');pt=pits(p['pore_tzone_per_m'],'T-zone pore spacing')
    pore=m('ADD',m('MULTIPLY',pc,m('SUBTRACT',1.,tz)),m('MULTIPLY',pt,tz))
    pore=m('MULTIPLY',pore,mp(g.noise(P,900.,2,.56,'Irregular pore occupancy'),.30,.72,.15,1.,'Sparse local density'))
    density=m('MULTIPLY',m('ADD',.35,m('ADD',m('MULTIPLY',tz,.45),m('MULTIPLY',cheek,.13))),m('SUBTRACT',1.,m('MULTIPLY',peri,.88)))
    fine=g.noise(P,6400.,2.,.55,'Fine epidermal microrelief (~0.16 mm)')
    microH=m('MULTIPLY',m('SUBTRACT',m('MULTIPLY',m('SUBTRACT',fine,.5),.31),m('MULTIPLY',pore,.72)),density)
    b2=g.N('ShaderNodeBump','Living sparse pore + fine normal');g.I(b2,{'Height':microH,'Distance':p['micro_distance_m'],'Strength':C['micro'],'Normal':b1.outputs['Normal']})
    nf=m('MULTIPLY',m('MULTIPLY',C['master'],skin),m('MAXIMUM',C['meso'],C['micro']));normal=_normal_mix(g,oldb.outputs['Normal'],b2.outputs['Normal'],nf,'Living normals / preserve old lip/crease')
    for link in outgoing:
        dst=link.to_socket;t.links.remove(link);t.links.new(normal,dst)
    # Explicit diagnostic layer outputs, not used by material wrapper unless inspected.
    for name,sock in [('Living skin fraction',skin),('Meso height',mesoH),('Micro height',microH),('SSS weight',ssnew),('SSS scale m',scaleNew)]:
        t.interface.new_socket(name=name,in_out='OUTPUT',socket_type='NodeSocketFloat');t.links.new(sock,go.inputs[name])
    g.layout(go)
    return {'nodes':len(t.nodes),'skin_outputs':['Pigment','Roughness','Meso height','Micro height','SSS weight','SSS scale m']}

def apply_skin(scene,prefix='D41',config=None):
    assert prefix=='D41' and scene.name.startswith('28 |');p=_params(config)
    source=next(s for s in bpy.data.scenes if s.name.startswith('27 |'));bpy.context.window.scene=source;bpy.context.view_layer.update();a=source.objects['D311 | '+m2.FACE];_,base=m2._coords(a);nd,pd=S._key_world(a,S.NKEY),S._key_world(a,S.PKEY)
    assert a.data.shape_keys.key_blocks[S.NKEY].value==1 and a.data.shape_keys.key_blocks[S.PKEY].value==0
    rr=S._region(a);center=np.median(S._read(a,'D311','SkinRest')[sorted(rr[2])],axis=0);protected=np.asarray([v.index for v in a.data.vertices if any(g.weight>0 for g in v.groups)])
    inside=set()
    for side in ('R','L'):
        for n in ('rim','canthi','upper_ring1','upper_ring2','lower_ring1','lower_ring2','contact_ring2'):inside|=m2._group(a,f'E24 {side} | {n}')
    bpy.context.window.scene=scene;bpy.context.view_layer.update();pending=[];stats={}
    for role in m2.SKIN_ROLES:
        x=source.objects['D311 | '+role];y=scene.objects[prefix+' | '+role];face=role==m2.FACE
        assert y.type=='MESH' and y.data!=x.data and y.data.users==1 and len(y.users_scene)==1 and y.users_scene[0]==scene
        exp=m2.SLOTS if face else ('skin',);assert len(y.material_slots)==len(exp) and all(s.link=='OBJECT' and s.material.name=='D311 | layered tissue | '+k for s,k in zip(y.material_slots,exp))
        assert np.array_equal(S._raw(x),S._raw(y)) and S._tri(x)==S._tri(y) and S._grp(x)==S._grp(y) and S._uv(x)==S._uv(y)
        assert np.array_equal(np.asarray([q.vector[:] for q in x.data.corner_normals]),np.asarray([q.vector[:] for q in y.data.corner_normals]))
        for pre in OLD:
            for k in FIELDS:assert np.array_equal(S._read(x,pre,k),S._read(y,pre,k)),(role,pre,k)
        ca,cb=S._color(x),S._color(y);assert (ca is None)==(cb is None) and (ca is None or np.array_equal(ca,cb))
        fs={k:S._read(y,'D311',k).copy() for k in FIELDS};assert all(y.data.attributes.get(prefix+'_'+k) is None for k in (*FIELDS,'ContactSafe'))
        if face:
            _,E=m2._coords(y);d=m2._distance(m2._edges(y.data,E),{i:0. for i in inside},limit=.003);u=np.clip(d/.003,0,1);fs['ContactSafe']=(u*u*(3-2*u)).astype(np.float32);assert np.all(fs['ContactSafe'][list(inside)]==0.)
        else:fs['ContactSafe']=np.ones(len(y.data.vertices),dtype=np.float32)
        if face:
            oldkeys=x.data.shape_keys.key_blocks;keys=y.data.shape_keys.key_blocks;assert set(keys.keys())==set(oldkeys.keys())
            for k in oldkeys:
                q=keys[k.name];assert q.value==k.value and q.relative_key.name==k.relative_key.name and np.array_equal(np.asarray([v.co[:] for v in k.data]),np.asarray([v.co[:] for v in q.data]))
            rr=S._region(y);edge=sorted(rr[0]&rr[1]);skinonly=sorted(set(range(len(S._raw(y))))-(rr[1]|rr[2]));assert edge and np.all(fs['LipD'][edge]==0) and np.all(fs['LipD'][skinonly]==0) and np.all(fs['LinerD'][list(inside)]>=.025-1e-8) and np.all(fs['LinerT'][list(inside)]==0)
        pending.append((role,y,exp,fs,S._finger(y)));stats[role]={'inherited_fields':len(OLD)*len(FIELDS),'new_mapped_fields':6,'new_contact_guard':1,'vertices':len(y.data.vertices)}
    oldctrl=bpy.data.node_groups['D311 | Makeup and tissue controls'];oldbase=bpy.data.node_groups['D311 | Layered living tissue'];oldverm=bpy.data.node_groups['D311 | '+VERM]
    controls={k:float(oldctrl.nodes[n].outputs[0].default_value) for k,n in m2.CONTROL_NAMES.items()};prior=float(oldverm.nodes[S.BOOST].outputs[0].default_value);relief=float(oldverm.nodes[D311.RELIEF].outputs[0].default_value)
    assert all(n.type!='GROUP' for n in oldctrl.nodes) and bpy.data.node_groups.get(prefix+' | Living Surface controls') is None
    ctrl=_copy_group(oldctrl,prefix);newctrl=_living_controls(prefix,p['controls']);base_t=_copy_group(oldbase,prefix,ctrl,oldctrl);verm=_copy_group(oldverm,prefix,ctrl,oldctrl)
    gstats={'skin':_modify_tree(base_t,prefix,newctrl,p,center),'vermilion':_modify_tree(verm,prefix,newctrl,p,center)};mats={}
    for k in m2.SLOTS:
        old=bpy.data.materials['D311 | layered tissue | '+k];name=prefix+' | layered tissue | '+k;assert bpy.data.materials.get(name) is None
        y=old.copy();y.name=name;assert y.name==name and y.node_tree!=old.node_tree;root=y.node_tree.nodes['Layered tissue'];assert root.node_tree==(oldverm if k=='vermilion' else oldbase);root.node_tree=verm if k=='vermilion' else base_t;mats[k]=y
    for role,y,exp,fs,fp in pending:
        m2._write_fields(y,prefix,fs)
        for i,k in enumerate(exp):y.material_slots[i].material=mats[k]
        bpy.context.view_layer.update();assert S._finger(y)==fp and all(np.array_equal(S._read(y,prefix,k),v) for k,v in fs.items())
    y=pending[0][1];keys=y.data.shape_keys.key_blocks;nk,pk=keys[S.NKEY],keys[S.PKEY];err=[];eye_err=[]
    try:
        for n in (0.,.5,1.):
            for b in (0.,.5,1.):
                nk.value=n;pk.value=b;bpy.context.view_layer.update();_,Q=m2._coords(y);e=base+(n-1)*nd+b*pd;error=float(np.max(np.linalg.norm(Q-e,axis=1)));assert error<=2e-7;err.append(error);eye_err.append(float(np.max(np.linalg.norm(Q[protected]-base[protected],axis=1))))
                ev=y.evaluated_get(bpy.context.evaluated_depsgraph_get());M=ev.to_mesh()
                try:
                    for pre in (*OLD,prefix):
                        for k in FIELDS:assert np.array_equal(S._read_mesh(M,pre,k),S._read(y,pre,k))
                    assert np.array_equal(S._read_mesh(M,prefix,'ContactSafe'),S._read(y,prefix,'ContactSafe'))
                finally:ev.to_mesh_clear()
    finally:nk.value=1;pk.value=0;bpy.context.view_layer.update()
    assert S._finger(y)==pending[0][4] and max(eye_err)<2e-7 and controls=={k:float(oldctrl.nodes[n].outputs[0].default_value) for k,n in m2.CONTROL_NAMES.items()} and prior==float(oldverm.nodes[S.BOOST].outputs[0].default_value) and relief==float(oldverm.nodes[D311.RELIEF].outputs[0].default_value)
    assert float(verm.nodes[S.BOOST].outputs[0].default_value)==prior and float(verm.nodes[D311.RELIEF].outputs[0].default_value)==relief
    return {'variant':'D41 independent regional Living Surface architecture, D311 COW','config':p,'roles':stats,'graphs':gstats,'prior_controls':controls,'prior_chroma':prior,'prior_lip_relief':relief,'pose_tests':len(err),'max_pose_error_m':max(err),'max_protected_error_m':max(eye_err),'lip_boundary':len(edge),'protected_liner':len(inside)}

def set_skin_control(prefix,key,value):
    assert key in CTRL_NAMES and 0<=float(value)<=1;bpy.data.node_groups[prefix+' | Living Surface controls'].nodes[CTRL_NAMES[key]].outputs[0].default_value=float(value)
def set_makeup(prefix,value):S.set_makeup(prefix,value)
def set_lip_chroma(prefix,value):S.set_lip_chroma(prefix,value)
def set_lip_relief(prefix,value):D311.set_relief(prefix,value)
