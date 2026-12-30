"""Label the native P2/T0 study without promoting it or changing any mesh."""
import argparse,hashlib,sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser();p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath);sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(src)==a.expected_sha and not a.out.exists() and len(bpy.data.scenes)==23
s=next(s for s in bpy.data.scenes if s.name.startswith('23 |'));o=s.objects['D37 | FaceFit and folded lid margins'];k=o.data.shape_keys.key_blocks
assert k['D37 | Rounded shallow vestibule'].value==1 and k['D36 | Neutral tissue continuity'].value==1 and k['D36 | Gentle purse • static pose'].value==0
s.name='23 | Nasal vestibule • Experimental study'
s['scope']='EXPERIMENTAL ONLY: local P2 anatomical recess is mechanically verified but retains visible inner plate under opposed low front lighting. Not promoted.'
s['scope_history']='S22 remains accepted working portrait. S23 preserves T0 and P2; key0 restores T0 same physical surface, not S22 visual normals.'
s['selected_working_scene']='22 | Coherent face • Editable expression study'
s['experimental_key']='D37 | Rounded shallow vestibule: 0 = T0 linear topology control; 1 = P2 rounded recess. Neither is visually accepted as replacement.'
bpy.context.window.scene=next(x for x in bpy.data.scenes if x.name.startswith('01 |'));bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(a.out),compress=True,relative_remap=True);assert sha(src)==a.expected_sha
