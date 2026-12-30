"""Label only the audited native S25 selection; do not mutate geometry."""
import argparse,hashlib,sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--selection',choices=('all-three','lip-brow-only','experimental'),required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath);sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(src)==a.expected_sha and not a.out.exists() and len(bpy.data.scenes)==25
s=next(s for s in bpy.data.scenes if s.name.startswith('25 |'));o=s.objects['D39 | FaceFit and folded lid margins'];k=o.data.shape_keys.key_blocks
assert k['D36 | Neutral tissue continuity'].value==1 and k['D36 | Gentle purse • static pose'].value==0 and len(k)==5
s.name='25 | Expressive details • '+('Experimental study' if a.selection=='experimental' else 'Editable working study')
s['scope']='Targeted lip chroma, brow infill'+(', supported upper lid and bound upper lashes.' if a.selection=='all-three' else '. Prior eye/lash structure retained.')
s['scope_history']='ARCHIVE: S22 remains the prior neutral portrait; S23/S24 are independent rejected studies. S25 static targeted detail revision; personal likeness not established.'
s['selected_working_scene']='22 | Coherent face • Editable expression study' if a.selection=='experimental' else s.name
s['static_eye_contract']='If selected, upper lid change is baked consistently into copied native key geometry; attached lashes match only the verified static resting aperture. No new animation rig; S22 is exact rollback.'
bpy.context.window.scene=next(x for x in bpy.data.scenes if x.name.startswith('01 |'));bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(a.out),compress=True,relative_remap=True)
assert sha(src)==a.expected_sha
