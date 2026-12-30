import bpy,sys,numpy as np
from pathlib import Path
for p in Path(__file__).resolve().parents:
    q=p/'day-3-8/surface'
    if (q/'surface_d38.py').is_file():sys.path.insert(0,str(q));break
else:raise RuntimeError('Missing prior Surface module')
from surface_d38 import m2,FIELDS,_read,_finger,_color,_key_world,_read_mesh,_region,NKEY,PKEY
OLD=('D33','D34','D36'); BOOST='10 Lip chroma / 0 = previous pigment'; VERM='Vermilion chroma tissue'

def _raw(o):return np.asarray([v.co[:] for v in o.data.vertices],dtype=np.float32)
def _tri(o):return tuple((tuple(p.vertices),p.material_index) for p in o.data.polygons)
def _grp(o):return tuple(tuple((o.vertex_groups[x.group].name,x.weight) for x in v.groups) for v in o.data.vertices)
def _uv(o):return {u.name:np.asarray([v.uv[:] for v in u.data],dtype=np.float32).tobytes() for u in o.data.uv_layers}
def _params(config):
    p={k:float(v) for k,v in dict(config).items()};assert set(p)=={'saturation','value','strength'} and 1<=p['saturation']<=1.35 and 1<=p['value']<=1.12 and 0<=p['strength']<=1
    return p

def _new_vermilion(prefix,tree,p):
    t=tree.copy();t.name=prefix+' | '+VERM;assert t.name==prefix+' | '+VERM
    find=lambda label: next(n for n in t.nodes if n.label==label)
    prev=find('M2: muted rose-brick pigment (no hue calibration)');dst=find('Optional lip color, not new lip geometry')
    assert prev.bl_idname==dst.bl_idname=='ShaderNodeMixRGB' and len(dst.inputs[2].links)==1 and dst.inputs[2].links[0].from_node==prev
    old=dst.inputs[2].links[0];src=old.from_socket;t.links.remove(old)
    n=t.nodes.new('ShaderNodeHueSaturation');n.name='D39 | Optional cosmetic chroma only';n.label='Optional cosmetic chroma only • unchanged hue';n.inputs['Hue'].default_value=.5;n.inputs['Saturation'].default_value=p['saturation'];n.inputs['Value'].default_value=p['value']
    v=t.nodes.new('ShaderNodeValue');v.name=v.label=BOOST;v.outputs[0].default_value=p['strength'];t.links.new(v.outputs[0],n.inputs['Fac']);t.links.new(src,n.inputs['Color']);t.links.new(n.outputs['Color'],dst.inputs[2])
    m2.G(t).layout(next(n for n in t.nodes if n.type=='GROUP_OUTPUT'));return t

def apply_surface(scene,prefix='D39',config=None,field_key=None,field_delta=None):
    assert prefix=='D39' and scene.name.startswith('25 |') and bool(field_key)==(field_delta is not None)
    p=_params(config);source=next(s for s in bpy.data.scenes if s.name.startswith('22 |'));bpy.context.window.scene=source;bpy.context.view_layer.update();a=source.objects['D36 | '+m2.FACE];_,base=m2._coords(a);nd,pd=_key_world(a,NKEY),_key_world(a,PKEY);assert a.data.shape_keys.key_blocks[NKEY].value==1 and a.data.shape_keys.key_blocks[PKEY].value==0
    D=np.zeros_like(base) if field_delta is None else np.asarray(field_delta,dtype=float);assert D.shape==base.shape and np.isfinite(D).all()
    r=_region(a);lipids=sorted(r[1]|r[2]);assert np.all(D[lipids]==0),'Lip geometry may not change'
    inside=set()
    for side in ('R','L'):
        for g in ('rim','canthi','upper_ring1','upper_ring2','lower_ring1','lower_ring2','contact_ring2'):inside|=m2._group(a,f'E24 {side} | {g}')
    bpy.context.window.scene=scene;bpy.context.view_layer.update();oldctrl=bpy.data.node_groups['D36 | Makeup and tissue controls'];params={k:float(oldctrl.nodes[n].outputs[0].default_value) for k,n in m2.CONTROL_NAMES.items()};assert m2._params(params)==params
    pending=[];stats={}
    for role in m2.SKIN_ROLES:
        x=source.objects['D36 | '+role];y=scene.objects[prefix+' | '+role];face=role==m2.FACE;assert y.type=='MESH' and y.data!=x.data and y.data.users==1 and len(y.users_scene)==1 and y.users_scene[0]==scene
        exp=m2.SLOTS if face else ('skin',);assert len(y.material_slots)==len(exp) and all(s.link=='OBJECT' and s.material.name=='D36 | layered tissue | '+k for s,k in zip(y.material_slots,exp))
        assert np.array_equal(_raw(x),_raw(y)) and _tri(x)==_tri(y) and _grp(x)==_grp(y) and _uv(x)==_uv(y)
        for pre in OLD:
            for k in FIELDS:assert np.array_equal(_read(x,pre,k),_read(y,pre,k)),(role,pre,k)
        ca,cb=_color(x),_color(y);assert (ca is None)==(cb is None) and (ca is None or np.array_equal(ca,cb))
        fs={k:_read(y,'D36',k).copy() for k in FIELDS};assert all(y.data.attributes.get(prefix+'_'+k) is None for k in FIELDS)
        if face:
            oldkeys=x.data.shape_keys.key_blocks;keys=y.data.shape_keys.key_blocks;assert set(keys.keys())==set(oldkeys.keys())|({field_key} if field_key else set())
            for k in oldkeys:
                q=keys[k.name];assert q.value==k.value and q.relative_key.name==k.relative_key.name and np.array_equal(np.asarray([v.co[:] for v in k.data]),np.asarray([v.co[:] for v in q.data]))
            if field_key:assert np.max(np.linalg.norm(_key_world(y,field_key)-D,axis=1))<=2e-7
            rr=_region(y);edge=sorted(rr[0]&rr[1]);skinonly=sorted(set(range(len(_raw(y))))-(rr[1]|rr[2]));assert edge and np.all(fs['LipD'][edge]==0) and np.all(fs['LipD'][skinonly]==0) and np.all(fs['LinerD'][list(inside)]>=.025-1e-8) and np.all(fs['LinerT'][list(inside)]==0)
        pending.append((role,y,exp,fs,_finger(y)));stats[role]={'inherited_fields':18,'new_mapped_fields':6,'vertices':len(y.data.vertices)}
    for n in ('Layered living tissue','Makeup and tissue controls',VERM):assert bpy.data.node_groups.get(prefix+' | '+n) is None
    for k in m2.SLOTS:assert bpy.data.materials.get(prefix+' | layered tissue | '+k) is None
    ctrl=m2._controls(prefix,params);base_tree=m2._tissue(prefix,ctrl);verm_tree=_new_vermilion(prefix,base_tree,p);mats={k:m2._material(prefix,verm_tree if k=='vermilion' else base_tree,k) for k in m2.SLOTS}
    for role,y,exp,fs,fp in pending:
        m2._write_fields(y,prefix,fs)
        for i,k in enumerate(exp):y.material_slots[i].material=mats[k]
        bpy.context.view_layer.update();assert _finger(y)==fp and all(np.array_equal(_read(y,prefix,k),v) for k,v in fs.items())
    y=pending[0][1];fs=pending[0][3];keys=y.data.shape_keys.key_blocks;nk,pk=keys[NKEY],keys[PKEY];fk=keys[field_key] if field_key else None;original=(nk.value,pk.value,fk.value if fk else 0.);states=[(1,0,0),(1,0,.5),(1,0,1)] if fk else [(1,0,0)];z=original[2];states += [(0,0,z),(.5,0,z),(1,0,z),(1,.5,z),(1,1,z),(1,0,z)];err=[]
    try:
        for n,b,c in states:
            nk.value=n;pk.value=b
            if fk:fk.value=c
            bpy.context.view_layer.update();_,Q=m2._coords(y);e=base+(n-1)*nd+b*pd+c*D;error=float(np.max(np.linalg.norm(Q-e,axis=1)));assert error<=2e-7;err.append(error)
            ev=y.evaluated_get(bpy.context.evaluated_depsgraph_get());M=ev.to_mesh()
            try:
                for pre in (*OLD,prefix):
                    for k in FIELDS:assert np.array_equal(_read_mesh(M,pre,k),_read(y,pre,k))
            finally:ev.to_mesh_clear()
    finally:
        nk.value=original[0];pk.value=original[1]
        if fk:fk.value=original[2]
        bpy.context.view_layer.update()
    assert _finger(y)==pending[0][4] and params=={k:float(oldctrl.nodes[n].outputs[0].default_value) for k,n in m2.CONTROL_NAMES.items()}
    return {'variant':'M2 + optional cosmetic vermilion chroma only','config':p,'roles':stats,'controls':params,'field_key':field_key,'pose_tests':len(err),'max_pose_error_m':max(err),'lip_boundary':len(edge),'protected_liner':len(inside),'lip_base_tree':base_tree.name,'vermilion_tree':verm_tree.name,'lip_control':BOOST}

def set_lip_chroma(prefix,value):
    assert 0<=float(value)<=1;t=bpy.data.node_groups[prefix+' | '+VERM];t.nodes[BOOST].outputs[0].default_value=float(value)
def set_makeup(prefix,value):m2.set_makeup(prefix,value)
