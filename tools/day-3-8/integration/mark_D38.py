"""Record selection without modifying the actual mesh or shape-key state."""
import argparse,hashlib,sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--decision',choices=('working','experimental'),required=True);p.add_argument('--key',required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath);sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(src)==a.expected_sha and not a.out.exists() and len(bpy.data.scenes)==24
s=next(s for s in bpy.data.scenes if s.name.startswith('24 |'));o=s.objects['D38 | FaceFit and folded lid margins'];k=o.data.shape_keys.key_blocks
assert k[a.key].value==1 and k['D36 | Neutral tissue continuity'].value==1 and k['D36 | Gentle purse • static pose'].value==0
if a.decision=='working':
    s.name='24 | Malar continuity • Editable working study'
    s['scope']='WORKING ANATOMICAL STUDY: verified bounded natural cheek surface gain; personal likeness not established.'
    s['scope_history']='S22 remains prior accepted control. S23 is the earlier rejected study. No width/height or eye/nose/closure changes.'
    s['selected_working_scene']=s.name
else:
    s.name='24 | Malar continuity • Experimental study'
    s['scope']='EXPERIMENTAL ONLY: mechanical study with unresolved whole-portrait or visual continuity gate. Not promoted.'
    s['scope_history']='S22 remains accepted working portrait. S23 and S24 retain independent experimental studies.'
    s['selected_working_scene']='22 | Coherent face • Editable expression study'
s['study_key']=a.key+': 0 restores the prior S22 geometry; 1 enables the selected experiment. Existing pose keys remain separate.'
bpy.context.window.scene=next(x for x in bpy.data.scenes if x.name.startswith('01 |'));bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(a.out),compress=True,relative_remap=True)
assert sha(src)==a.expected_sha
