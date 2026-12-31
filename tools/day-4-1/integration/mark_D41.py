"""Label the independently reviewed current scene without editing portrait data."""
import argparse, hashlib, sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--expected-sha',required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--accepted',nargs='*',choices=('skin','anatomy','eyes','curl','hair-material'),default=[])
a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
src=Path(bpy.data.filepath)
def sha(x):
    with x.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(src)==a.expected_sha and not a.out.exists() and len(bpy.data.scenes)==28
s=next(s for s in bpy.data.scenes if s.name.startswith('28 |'))
face=s.objects['D41 | FaceFit and folded lid margins']
k=face.data.shape_keys.key_blocks
assert k['D36 | Neutral tissue continuity'].value==1 and k['D36 | Gentle purse • static pose'].value==0
selected=set(a.accepted)
shared='D41 | Shared multiview width study'
assert (shared in k)==('anatomy' in selected)
if 'anatomy' in selected: assert k[shared].value==1
s['scope']='Selected bounded static component studies: '+', '.join(a.accepted)+'. Portrait identity, full optical realism and dynamic acceptance not established.'
s['scope_history']='S27 is accepted prior control; all 27 historic scenes remain intact.'
s['selected_working_scene']=s.name if selected else next(x.name for x in bpy.data.scenes if x.name.startswith('27 |'))
s['static_contract']='Native edited scene; selected controls independently assessed. No new dynamic rig.'
bpy.context.window.scene=next(x for x in bpy.data.scenes if x.name.startswith('01 |'))
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(a.out),compress=True,relative_remap=True)
assert sha(src)==a.expected_sha
