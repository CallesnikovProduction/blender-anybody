import bpy,sys,numpy as np
from pathlib import Path
for p in Path(__file__).resolve().parents:
    q=p/'day-3-9/surface'
    if (q/'surface_d39.py').is_file():sys.path.insert(0,str(q));break
else:raise RuntimeError('Missing prior Surface module')
import surface_d39 as S
m2=S.m2; FIELDS=S.FIELDS; OLD=(*S.OLD,'D39');RELIEF='11 Longitudinal lip microrelief / 0 = previous D39';VERM=S.VERM

def _params(config):
    p={k:float(v) for k,v in dict(config).items()};keys={'strength','depth_m','across_per_m','along_per_m','depth_axis_per_m','warp_per_m','warp_cells','fan_per_m','trough_lo','trough_hi','fade_start_m','fade_full_m','upper_weight'};assert set(p)==keys and all(np.isfinite(v) for v in p.values())
    assert 0<=p['strength']<=1 and 0<p['depth_m']<=.00008 and 600<=p['across_per_m']<=2000 and 50<=p['along_per_m']<=350 and p['across_per_m']>=4*p['along_per_m'] and 50<=p['depth_axis_per_m']<=400 and 70<=p['warp_per_m']<=350 and 0<=p['warp_cells']<=.6 and 0<=p['fan_per_m']<=40 and .1<=p['trough_lo']<p['trough_hi']<=.65 and 0<=p['fade_start_m']<p['fade_full_m']<=.008 and .25<=p['upper_weight']<=1
    return p

def _copy_group(old,prefix,ctrl=None,oldctrl=None):
    newname=old.name.replace('D39 | ',prefix+' | ',1);assert bpy.data.node_groups.get(newname) is None
    t=old.copy();t.name=newname;assert t.name==newname
    for n in t.nodes:
        if n.type=='GROUP':assert ctrl is not None and n.node_tree==oldctrl;n.node_tree=ctrl
        if n.type=='ATTRIBUTE' and n.attribute_name.startswith('D39_'):
            a=n.attribute_name;n.attribute_name=prefix+a[3:]
            if n.label==a:n.label=n.attribute_name
    return t

def _relief_tree(t,prefix,p,center):
    find=lambda label: next(n for n in t.nodes if n.label==label)
    bs=find('Skin dielectric + shallow regional SSS');prev=find('Subtle 24μm native metric bump, no displacement')
    assert bs.bl_idname=='ShaderNodeBsdfPrincipled' and prev.bl_idname=='ShaderNodeBump' and len(bs.inputs['Normal'].links)==1 and bs.inputs['Normal'].links[0].from_node==prev
    old=bs.inputs['Normal'].links[0];src=old.from_socket;t.links.remove(old);g=m2.G(t)
    rest=next(n for n in t.nodes if n.type=='ATTRIBUTE' and n.attribute_name==prefix+'_SkinRest').outputs['Vector'];lipd=next(n for n in t.nodes if n.type=='ATTRIBUTE' and n.attribute_name==prefix+'_LipD').outputs['Fac'];upper=find('Local upper/lower vermilion separation').outputs[0];z=find('Anchored rest coordinate').outputs
    x=g.m('SUBTRACT',z['X'],float(center[0]),label='Rest lateral lip coordinate');y=g.m('SUBTRACT',z['Y'],float(center[1]));zz=g.m('SUBTRACT',z['Z'],float(center[2]),label='Rest longitudinal lip coordinate')
    fan=g.m('ADD',1.,g.m('MULTIPLY',g.m('ABSOLUTE',zz),p['fan_per_m']),label='Gentle irregular radial fan')
    warp=g.noise(rest,p['warp_per_m'],1.3,.55,'Broad warp; avoid parallel repeated lines')
    u=g.m('ADD',g.m('MULTIPLY',g.m('MULTIPLY',x,fan),p['across_per_m']),g.m('MULTIPLY',g.m('SUBTRACT',warp,.5),p['warp_cells']))
    q=g.N('ShaderNodeCombineXYZ','Metric anisotropic lip coordinates');g.I(q,{'X':u,'Y':g.m('MULTIPLY',zz,p['along_per_m']),'Z':g.m('MULTIPLY',y,p['depth_axis_per_m'])})
    fine=g.noise(q.outputs['Vector'],1.,1.15,.57,'Irregular longitudinal tissue troughs')
    furrow=g.map(fine,p['trough_lo'],p['trough_hi'],1.,0.,'Soft trough profile, not a black line')
    amp=g.m('ADD',.60,g.m('MULTIPLY',g.noise(rest,175.,1.2,.56,'Broad natural loss and gain of furrow depth'),.40))
    height=g.m('MULTIPLY',g.m('MULTIPLY',furrow,amp),-1.,label='Negative relief only, no pigment')
    b=g.N('ShaderNodeBump','Longitudinal lip tissue microrelief (metric)');b.name='D311 | Lip tissue bump';g.I(b,{'Height':height,'Strength':1.,'Distance':p['depth_m'],'Normal':src})
    fade=g.map(lipd,p['fade_start_m'],p['fade_full_m'],0.,1.,'Native vermilion edge fade')
    lower=g.m('SUBTRACT',1.,g.m('MULTIPLY',upper,1.-p['upper_weight']),label='Lower body microrelief emphasis')
    v=g.N('ShaderNodeValue',RELIEF);v.name=RELIEF;v.outputs[0].default_value=p['strength'];fac=g.m('MULTIPLY',v.outputs[0],g.m('MULTIPLY',fade,lower),label='Independent relief strength × native core')
    mix=g.N('ShaderNodeMix','Normal-only mix • zero restores previous normal');mix.name='D311 | Lip normal only';mix.data_type='VECTOR';mix.factor_mode='UNIFORM';mix.clamp_factor=True
    assert mix.inputs[0].identifier=='Factor_Float' and mix.inputs[4].identifier=='A_Vector' and mix.inputs[5].identifier=='B_Vector' and mix.outputs[1].identifier=='Result_Vector'
    g.I(mix,{0:fac,4:src,5:b.outputs['Normal']});t.links.new(mix.outputs[1],bs.inputs['Normal'])
    g.layout(next(n for n in t.nodes if n.type=='GROUP_OUTPUT'));return t

def apply_surface(scene,prefix='D311',config=None):
    assert prefix=='D311' and scene.name.startswith('27 |');p=_params(config)
    source=next(s for s in bpy.data.scenes if s.name.startswith('25 |'));bpy.context.window.scene=source;bpy.context.view_layer.update();a=source.objects['D39 | '+m2.FACE];_,base=m2._coords(a);nd,pd=S._key_world(a,S.NKEY),S._key_world(a,S.PKEY)
    assert a.data.shape_keys.key_blocks[S.NKEY].value==1 and a.data.shape_keys.key_blocks[S.PKEY].value==0
    rr=S._region(a);center=np.median(S._read(a,'D39','SkinRest')[sorted(rr[2])],axis=0);assert np.isfinite(center).all()
    inside=set();protected=np.asarray([v.index for v in a.data.vertices if any(g.weight>0 for g in v.groups)])
    for side in ('R','L'):
        for g in ('rim','canthi','upper_ring1','upper_ring2','lower_ring1','lower_ring2','contact_ring2'):inside|=m2._group(a,f'E24 {side} | {g}')
    bpy.context.window.scene=scene;bpy.context.view_layer.update();pending=[];stats={}
    for role in m2.SKIN_ROLES:
        x=source.objects['D39 | '+role];y=scene.objects[prefix+' | '+role];face=role==m2.FACE
        assert y.type=='MESH' and y.data!=x.data and y.data.users==1 and len(y.users_scene)==1 and y.users_scene[0]==scene
        exp=m2.SLOTS if face else ('skin',);assert len(y.material_slots)==len(exp) and all(s.link=='OBJECT' and s.material.name=='D39 | layered tissue | '+k for s,k in zip(y.material_slots,exp))
        assert np.array_equal(S._raw(x),S._raw(y)) and S._tri(x)==S._tri(y) and S._grp(x)==S._grp(y) and S._uv(x)==S._uv(y)
        assert np.array_equal(np.asarray([q.vector[:] for q in x.data.corner_normals]),np.asarray([q.vector[:] for q in y.data.corner_normals]))
        for pre in OLD:
            for k in FIELDS:assert np.array_equal(S._read(x,pre,k),S._read(y,pre,k)),(role,pre,k)
        ca,cb=S._color(x),S._color(y);assert (ca is None)==(cb is None) and (ca is None or np.array_equal(ca,cb))
        fs={k:S._read(y,'D39',k).copy() for k in FIELDS};assert all(y.data.attributes.get(prefix+'_'+k) is None for k in FIELDS)
        if face:
            oldkeys=x.data.shape_keys.key_blocks;keys=y.data.shape_keys.key_blocks;assert set(keys.keys())==set(oldkeys.keys())
            for k in oldkeys:
                q=keys[k.name];assert q.value==k.value and q.relative_key.name==k.relative_key.name and np.array_equal(np.asarray([v.co[:] for v in k.data]),np.asarray([v.co[:] for v in q.data]))
            rr=S._region(y);edge=sorted(rr[0]&rr[1]);skinonly=sorted(set(range(len(S._raw(y))))-(rr[1]|rr[2]));assert edge and np.all(fs['LipD'][edge]==0) and np.all(fs['LipD'][skinonly]==0) and np.all(fs['LinerD'][list(inside)]>=.025-1e-8) and np.all(fs['LinerT'][list(inside)]==0)
        pending.append((role,y,exp,fs,S._finger(y)));stats[role]={'inherited_fields':len(OLD)*len(FIELDS),'new_mapped_fields':6,'vertices':len(y.data.vertices)}
    oldctrl=bpy.data.node_groups['D39 | Makeup and tissue controls'];oldbase=bpy.data.node_groups['D39 | Layered living tissue'];oldverm=bpy.data.node_groups['D39 | '+VERM]
    assert all(n.type!='GROUP' for n in oldctrl.nodes)
    controls={k:float(oldctrl.nodes[n].outputs[0].default_value) for k,n in m2.CONTROL_NAMES.items()};prior=float(oldverm.nodes[S.BOOST].outputs[0].default_value)
    ctrl=_copy_group(oldctrl,prefix);base_t=_copy_group(oldbase,prefix,ctrl,oldctrl);verm=_relief_tree(_copy_group(oldverm,prefix,ctrl,oldctrl),prefix,p,center);mats={}
    for k in m2.SLOTS:
        old=bpy.data.materials['D39 | layered tissue | '+k];name=prefix+' | layered tissue | '+k;assert bpy.data.materials.get(name) is None
        y=old.copy();y.name=name;assert y.name==name and y.node_tree!=old.node_tree;root=y.node_tree.nodes['Layered tissue'];assert root.node_tree==(oldverm if k=='vermilion' else oldbase);root.node_tree=verm if k=='vermilion' else base_t;mats[k]=y
    for role,y,exp,fs,fp in pending:
        m2._write_fields(y,prefix,fs)
        for i,k in enumerate(exp):y.material_slots[i].material=mats[k]
        bpy.context.view_layer.update();assert S._finger(y)==fp and all(np.array_equal(S._read(y,prefix,k),v) for k,v in fs.items())
    y=pending[0][1];fs=pending[0][3];key=y.data.shape_keys.key_blocks;nk,pk=key[S.NKEY],key[S.PKEY];assert nk.value==1 and pk.value==0;err=[];eye_err=[]
    try:
        for n,b in ((n,b) for n in (0.,.5,1.) for b in (0.,.5,1.)):
            nk.value=n;pk.value=b;bpy.context.view_layer.update();_,Q=m2._coords(y);e=base+(n-1)*nd+b*pd;error=float(np.max(np.linalg.norm(Q-e,axis=1)));assert error<=2e-7;err.append(error);eye_err.append(float(np.max(np.linalg.norm(Q[protected]-base[protected],axis=1))))
            ev=y.evaluated_get(bpy.context.evaluated_depsgraph_get());M=ev.to_mesh()
            try:
                for pre in (*OLD,prefix):
                    for k in FIELDS:assert np.array_equal(S._read_mesh(M,pre,k),S._read(y,pre,k))
            finally:ev.to_mesh_clear()
    finally:nk.value=1;pk.value=0;bpy.context.view_layer.update()
    assert S._finger(y)==pending[0][4] and max(eye_err)<2e-7 and controls=={k:float(oldctrl.nodes[n].outputs[0].default_value) for k,n in m2.CONTROL_NAMES.items()} and prior==float(oldverm.nodes[S.BOOST].outputs[0].default_value)
    rr=S._region(y);I=np.asarray(sorted(rr[1]));d=fs['LipD'];t=np.clip((d[I]-p['fade_start_m'])/(p['fade_full_m']-p['fade_start_m']),0,1);fall=t*t*(3-2*t)
    return {'variant':'Regional directional lip normal only, native D39 COW','config':p,'roles':stats,'controls':controls,'prior_chroma':prior,'relief_control':RELIEF,'pose_tests':len(err),'max_pose_error_m':max(err),'max_protected_pose_error_m':max(eye_err),'lip_boundary':len(edge),'protected_liner':len(inside),'vermilion_points':len(I),'core_nonzero':int(np.count_nonzero(fall>0)),'core_full':int(np.count_nonzero(fall>=1)),'core_percentiles':np.percentile(fall,[0,25,50,75,100]).tolist(),'native_model_center_m':center.tolist()}

def set_relief(prefix,value):
    assert 0<=float(value)<=1;bpy.data.node_groups[prefix+' | '+VERM].nodes[RELIEF].outputs[0].default_value=float(value)
def set_lip_chroma(prefix,value):S.set_lip_chroma(prefix,value)
def set_makeup(prefix,value):S.set_makeup(prefix,value)
