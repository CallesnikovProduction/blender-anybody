"""One editable, isolated native AREA key; no geometry, shader, camera or world edit.
All model/scene identifiers, source validation and recipe values are supplied by caller.
Blender 4.3.2. The caller owns integration, output path and archive preservation.
"""
import math
import bpy
from mathutils import Vector

def _state(o, deps):
    e=o.evaluated_get(deps)
    return dict(matrix=[list(row) for row in e.matrix_world],
                location=list(e.matrix_world.translation), rotation_mode=o.rotation_mode,
                rotation_euler=list(o.rotation_euler), shape=o.data.shape,
                energy=float(o.data.energy), width=float(o.data.size),
                height=float(o.data.size_y), color=list(o.data.color),
                hidden=bool(o.hide_render))

def _equal(a,b,tol=1e-5):
    return abs(float(a)-float(b))<=tol

def _validate_recipe(recipe):
    assert set(recipe)=={'location','aim','width','height','energy'}
    assert len(recipe['location'])==len(recipe['aim'])==3
    assert all(math.isfinite(float(x)) for x in [*recipe['location'],*recipe['aim'],recipe['width'],recipe['height'],recipe['energy']])
    assert all(float(recipe[k])>0. for k in ('width','height','energy'))
    assert (Vector(recipe['aim'])-Vector(recipe['location'])).length>1e-4

def _matches(o,recipe,deps):
    st=_state(o,deps); e=o.evaluated_get(deps)
    assert st['shape']=='RECTANGLE' and not st['hidden']
    assert (Vector(st['location'])-Vector(recipe['location'])).length<1e-5
    aim=(Vector(recipe['aim'])-Vector(recipe['location'])).normalized()
    got=(e.matrix_world.to_quaternion()@Vector((0.,0.,-1.))).normalized()
    assert got.dot(aim)>.99999
    assert all(_equal(st[k],recipe[k],1e-4) for k in ('width','height','energy'))
    return st

def apply_key(scene, config, reverse=False):
    """Apply one recipe, or restore its source, with exact unrelated light/scene guards."""
    assert set(config)=={'scene_prefix','source_view_layer','key_name','source','candidate'}
    assert scene.name.startswith(config['scene_prefix'])
    for k in ('source','candidate'): _validate_recipe(config[k])
    src,dst=(config['candidate'],config['source']) if reverse else (config['source'],config['candidate'])
    assert _equal(src['energy'],dst['energy']), 'This direction/size trial holds key energy'
    bpy.context.window.scene=scene
    bpy.context.window.view_layer=scene.view_layers[config['source_view_layer']]
    bpy.context.view_layer.update()
    deps=bpy.context.evaluated_depsgraph_get();assert deps.scene==scene
    o=scene.objects[config['key_name']]
    assert o.type=='LIGHT' and o.data.type=='AREA' and o.data.shape=='RECTANGLE'
    assert len(o.users_scene)==1 and o.users_scene[0]==scene and o.data.users==1
    assert o.parent is None and not o.constraints and not o.animation_data and not o.data.animation_data
    before=_matches(o,src,deps)
    others={q.name:_state(q,deps) for q in scene.objects if q.type=='LIGHT' and q!=o}
    camera=scene.camera
    camera_before=[list(row) for row in camera.evaluated_get(deps).matrix_world] if camera else None
    world=scene.world
    color_state=(scene.view_settings.view_transform,scene.view_settings.look,scene.view_settings.exposure,scene.view_settings.gamma)
    o.location=dst['location']
    o.rotation_mode='XYZ'
    o.rotation_euler=(Vector(dst['aim'])-o.location).to_track_quat('-Z','Y').to_euler()
    o.data.size=float(dst['width']);o.data.size_y=float(dst['height'])
    bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get()
    after=_matches(o,dst,deps)
    assert others=={q.name:_state(q,deps) for q in scene.objects if q.type=='LIGHT' and q!=o}
    assert scene.camera==camera and (not camera or camera_before==[list(row) for row in camera.evaluated_get(deps).matrix_world])
    assert scene.world==world and color_state==(scene.view_settings.view_transform,scene.view_settings.look,scene.view_settings.exposure,scene.view_settings.gamma)
    assert before['color']==after['color'] and _equal(before['energy'],after['energy'])
    return {'scene':scene.name,'key':o.name,'direction_and_size_only':True,'reverse':bool(reverse),'before':before,'after':after,
            'other_lights_exact':True,'camera_world_color_unchanged':True,
            'setting_is_editable_native_area_light':True}

def apply_window_look(scene, prefix, config, reverse=False):
    """Assembly interface. Select one externally configured native Window look.
    To restore exact prior orientation/size call again with reverse=True and the same config.
    The config is purely model-scene lighting controls, not source-photo registration.
    The return report includes both editable recipes and the actual evaluated key matrices.
    """
    assert config['key_name'].startswith(prefix+' | '), 'Mismatched target prefix'
    return apply_key(scene,config,reverse=reverse)
