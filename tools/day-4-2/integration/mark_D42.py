"""Label tested, non-promoted continuous surface study without modifying native payload."""
import argparse, hashlib, sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True)
p.add_argument('--accepted',action='store_true');a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
src=Path(bpy.data.filepath)
def sha(x):
    with x.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(src)==a.expected_sha and not a.out.exists() and len(bpy.data.scenes)==29
s=next(s for s in bpy.data.scenes if s.name.startswith('29 |'))
prior=next(s for s in bpy.data.scenes if s.name.startswith('28 |'))
f=s.objects['D42 | FaceFit and folded lid margins'];k=f.data.shape_keys.key_blocks
assert k['D36 | Neutral tissue continuity'].value==1 and k['D36 | Gentle purse • static pose'].value==0
assert k['D42 | Connected cheek and jaw • continuous study'].value == 1
s['scope']='Continuous retessellation and coupled face/support field, static study. '+('Selected for bounded local improvement.' if a.accepted else 'Experiment, not promoted: visible gain unconfirmed.')
s['scope_history']='All 28 historic scenes retained. S28 is the prior accepted portrait; S29 key zero is neutral T0 topology control.'
s['selected_working_scene']=s.name if a.accepted else prior.name
s['static_contract']='Editable paired face/support key; no identity, optical physiology or dynamic rig claim.'
bpy.context.window.scene=next(x for x in bpy.data.scenes if x.name.startswith('01 |'))
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(a.out),compress=True,relative_remap=True)
assert sha(src)==a.expected_sha
