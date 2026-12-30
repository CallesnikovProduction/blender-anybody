"""Expose a physically checked inner-scleral experiment as an exclusive view layer.
The default editable portrait retains the prior I ocular bodies; no duplicate
opaque globe surfaces are rendered in any layer. No external reference data.
"""
from pathlib import Path
import sys,bpy
# Source-only packaging keeps the author module sibling anatomy/; for a local
# staged integration the caller may provide it via PYTHONPATH.
try:
    from ocular_cup_guarded import apply_ocular_cup
except ModuleNotFoundError:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'anatomy'))
    from ocular_cup_guarded import apply_ocular_cup

def all_layers(lc):
    yield lc
    for q in lc.children:yield from all_layers(q)

def add_guarded_cup(scene,prefix='D210'):
    if not scene.name.startswith('16 |'):raise ValueError('Experiment only on isolated new scene')
    colname=prefix+' | Optional guarded scleral experiment'
    layer_name='Daylight | guarded cup experiment'
    assert colname not in bpy.data.collections and layer_name not in scene.view_layers
    c=bpy.data.collections.new(colname);scene.collection.children.link(c)
    orig={s:scene.objects[prefix+' | Scleral volume '+s]for s in 'RL'}
    original_names={s:o.name for s,o in orig.items()}; clones={}
    try:
        for side,o in orig.items():
            assert set(o.users_scene)=={scene} and o.data.users==1
            o.name=prefix+' | temporary preserved sclera '+side
            v=o.copy();v.data=o.data.copy();v.name=original_names[side];c.objects.link(v);clones[side]=v
        result=apply_ocular_cup(scene,prefix=prefix)
        for side,ob in clones.items():
            ob.name=prefix+' | Experimental scleral cup '+side
            ob['scope']='Isolated mechanically validated interior cup; local optical transition only, NOT a complete eye or identity approval.'
    finally:
        for side,o in orig.items():o.name=original_names[side]
    v=scene.view_layers.new(layer_name);v.use=False
    for ly in scene.view_layers:
        for lc in all_layers(ly.layer_collection):
            name=lc.name
            if name==colname:lc.exclude=ly!=v
            if name==prefix+' | Scleral volume pair':lc.exclude=ly==v
            if ly==v and ('groom' in name.lower() or 'lash' in name.lower() or 'brow' in name.lower() or 'datums' in name.lower()):
                lc.exclude=True
    scene['ocular_experiment']='Default uses prior I. In Daylight | guarded cup experiment only the guarded alternative sclera is enabled; cornea retained, groom hidden. Not promoted.'
    return {'status':'EXPERIMENT_ONLY','shape':result,'objects':[o.name for o in clones.values()],'view_layer':v.name}
