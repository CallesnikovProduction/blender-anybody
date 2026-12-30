import bpy

def apply_iris_pigment(scene,prefix='D34',attenuation=(.66,.60,.44)):
    assert scene.name.startswith('20 |')
    assert len(attenuation)==3 and all(.35<=float(k)<=1. for k in attenuation)
    objs=[scene.objects[prefix+' | Iris diaphragm '+s] for s in ('R','L')]
    for o in objs:
        assert o.type=='MESH' and len(o.users_scene)==1 and o.users_scene[0]==scene
        assert len(o.material_slots)==1 and o.material_slots[0].link=='OBJECT'
        assert o.data.uv_layers.get('D28_OPTICAL_UV')
    old=objs[0].material_slots[0].material
    assert old==objs[1].material_slots[0].material and old.name=='D28 | two_interface_aqueous | iris'
    t0=old.node_tree; b0=t0.nodes['Principled BSDF']; scalar=t0.nodes['Math.008']; assert scalar.operation=='ADD' and abs(scalar.inputs[0].default_value-.151)<1e-6
    assert b0.label=='Geometric iris and aperture, not mapped onto shell' and b0.inputs['Base Color'].links[0].from_node==scalar
    assert b0.inputs['Emission Strength'].default_value==0 and b0.inputs['Transmission Weight'].default_value==0
    assert t0.nodes['UV Map'].uv_map=='D28_OPTICAL_UV' and not any(n.type=='GROUP' for n in t0.nodes)
    name=prefix+' | Iris pigment • muted brown-olive hypothesis'; assert bpy.data.materials.get(name) is None
    mat=old.copy();mat.name=name;t=mat.node_tree;assert t is not t0
    bs=t.nodes['Principled BSDF'];ln=bs.inputs['Base Color'].links[0];src=ln.from_socket;t.links.remove(ln)
    n=t.nodes.new('ShaderNodeMixRGB');n.name='Biological pigment attenuation';n.label='Diffuse spectral attenuation only | inherited radial variation';n.blend_type='MULTIPLY';n.inputs[0].default_value=1.;n.inputs[2].default_value=(*attenuation,1.);n.location=(bs.location.x-230,bs.location.y+180)
    t.links.new(src,n.inputs[1]);t.links.new(n.outputs[0],bs.inputs['Base Color'])
    for o in objs:o.material_slots[0].material=mat
    return {'material':mat.name,'source':old.name,'attenuation':list(attenuation),'role_names':[o.name for o in objs],'scope':'albedo only; inherited radial field, roughness, IOR, geometry, glints, cornea/sclera/pupil unchanged'}
