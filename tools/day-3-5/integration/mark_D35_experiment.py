"""Save a separate labeled experimental scene. Only release metadata/name changes."""
import argparse,hashlib,sys,json
from pathlib import Path
import bpy
p=argparse.ArgumentParser();p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath);sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(src)==a.expected_sha and not a.out.exists() and len(bpy.data.scenes)==21
s=next(s for s in bpy.data.scenes if s.name.startswith('21 |'))
o=s.objects['D35 | FaceFit and folded lid margins'];assert o.data.shape_keys.key_blocks['D35 | Continuous perioral depth'].value==1
s.name='21 | Perioral continuity • Experimental study'
s['scope']='EXPERIMENTAL ONLY: rejected as working geometry after multi-view visual comparison. Editable P0/P1 study.'
s['scope_history']='S20 remains accepted working portrait. P0 linear subdivision and P1 continuous depth failed visual promotion; archive 01–20 untouched.'
s['selected_working_scene']='20 | Portrait character'
s['experimental_key']='D35 | Continuous perioral depth: 0 = P0 linear topology control; 1 = P1 depth fairing. Neither is promoted.'
bpy.context.window.scene=next(x for x in bpy.data.scenes if x.name.startswith('01 |'));bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(a.out),compress=True,relative_remap=True)
assert sha(src)==a.expected_sha
