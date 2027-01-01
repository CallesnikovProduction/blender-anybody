"""Mark reviewed selection on a copy; no geometry edits or source media."""
import argparse,hashlib,sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);p.add_argument('--expected-sha',required=True);p.add_argument('--selection',choices=('groom','groom-study','hold'),required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath);assert hashlib.sha256(src.read_bytes()).hexdigest()==a.expected_sha;assert not a.out.exists() and a.out.resolve()!=src.resolve()
ss={int(s.name[:2]):s for s in bpy.data.scenes};assert set(ss)==set(range(1,40));s=ss[39];assert bpy.context.window.scene==ss[1]
m=bpy.data.materials.get('D53 | Layered dry and moist vermilion');assert m is not None;assert m.node_tree.nodes['D53 | Vermilion epithelium / 0 = inherited optics'].outputs[0].default_value==0
s['selected_working_scene']=s.name if a.selection=='groom' else ss[35].name
s['selected_engineering_scene']=ss[36].name
s['scope']='Static editable reference-first reconstruction. Selection: '+a.selection+'. No exact appearance or animation claim.'
s['static_contract']='Static native study; optional vermilion closure is disabled (0). Not animation, identity validation, or calibrated anatomy.'
assert not (bpy.data.images or bpy.data.libraries or bpy.data.texts or bpy.utils.blend_paths())
bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(a.out.resolve()),compress=True,relative_remap=True)
assert hashlib.sha256(src.read_bytes()).hexdigest()==a.expected_sha
