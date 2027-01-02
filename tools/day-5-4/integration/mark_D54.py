"""Mark reviewed style selection on an exact copy, preserving neutral form."""
import argparse,hashlib,sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);p.add_argument('--expected-sha',required=True);p.add_argument('--selection',choices=('style','style-study'),required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath);assert hashlib.sha256(src.read_bytes()).hexdigest()==a.expected_sha;assert not a.out.exists() and a.out.resolve()!=src.resolve()
ss={int(s.name[:2]):s for s in bpy.data.scenes};assert set(ss)==set(range(1,41));s=ss[40];assert bpy.context.window.scene==ss[1]
face=s.objects['D54 | FaceFit and folded lid margins'];K=face.data.shape_keys.key_blocks
assert K['D36 | Gentle purse • static pose'].value==0 and K['D54 | Gentle infraorbital cushion • static form'].value==0
assert 'D54 | Coat look • independent cosmetic controls' in bpy.data.node_groups
s['selected_working_scene']=s.name if a.selection=='style' else ss[39].name
s['selected_engineering_scene']=ss[36].name
s['scope']='Editable reference-specific makeup and brow styling. Selection: '+a.selection+'. No exact likeness or animation claim.'
s['pose_instructions']='Neutral: old Gentle purse 0. Existing optional static purse: Gentle purse 1. New stronger purse rejected; never bake it into neutral.'
s['under_eye_study']='Gentle infraorbital cushion default0; optional technically tested study, visual benefit not established.'
s['makeup_instructions']='Coat look controls: master 0 restores prior look; 1 enables the separate coat style. See node group.'
assert not (bpy.data.images or bpy.data.libraries or bpy.data.texts or bpy.utils.blend_paths())
bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(a.out.resolve()),compress=True,relative_remap=True);assert hashlib.sha256(src.read_bytes()).hexdigest()==a.expected_sha
