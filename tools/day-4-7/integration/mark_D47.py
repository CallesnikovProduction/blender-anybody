"""Mark the verified unified carrier as an isolated technical study, not a portrait promotion."""
import argparse, hashlib, sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath)
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(src)==a.expected_sha and not a.out.exists() and len(bpy.data.scenes)==34
s=next(x for x in bpy.data.scenes if x.name.startswith('34 |'));prior=next(x for x in bpy.data.scenes if x.name.startswith('33 |'))
s['scope']='Editable unified face and cranial carrier; independently verified technical substrate. No visual likeness improvement or eyelid promotion claimed.'
s['selected_working_scene']=prior.name
s['scope_history']='All 33 prior scenes retained. Scene34 is the neutral unified carrier study; Scene33 remains selected. The annular lid experiments were withheld due to native shell contact regression.'
s['source_media']='No photographs, video, or registration data embedded.'
s['static_contract']='Static native study, not animation/rig or validation of exact identity.'
bpy.context.window.scene=next(x for x in bpy.data.scenes if x.name.startswith('01 |'));bpy.context.preferences.filepaths.save_version=0
assert not(bpy.data.images or bpy.data.libraries or bpy.data.texts or bpy.utils.blend_paths() or any(x.library_weak_reference for x in bpy.data.user_map()))
bpy.ops.wm.save_as_mainfile(filepath=str(a.out.resolve()),compress=True,relative_remap=True);assert sha(src)==a.expected_sha
