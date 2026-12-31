"""Mark the selected static portrait after independent candidate evidence."""
import argparse,hashlib,sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--accepted',nargs='*',choices=('anatomy','surface','groom','brows','lashes','lighting'),default=[]);p.add_argument('--technical-exterior',action='store_true')
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath)
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(src)==a.expected_sha and not a.out.exists() and len(bpy.data.scenes)==36
s=next(x for x in bpy.data.scenes if x.name.startswith('36 |'));prior=next(x for x in bpy.data.scenes if x.name.startswith('35 |'))
accepted=sorted(set(a.accepted));s['scope']='Static editable reference-directed coherent portrait study. Accepted bounded components: '+(', '.join(accepted) or 'none')+'. No exact likeness or animation claim.'
s['selected_working_scene']=s.name if any(x!='lighting' for x in accepted) else prior.name
s['selected_engineering_scene']=s.name if a.technical_exterior or accepted else prior.name
s['technical_scope']='Closed native outer ocular representation verified; no visual optics repair claimed.' if a.technical_exterior else 'No technical exterior acceptance.'
s['scope_history']='All 35 prior scenes retained, including the unified technical study. Selected changes independently checked; rejected trials not promoted.'
s['source_media']='No photographs, video or registration data embedded.'
s['static_contract']='Static native study, not animation/rig or validation of exact identity.'
bpy.context.window.scene=next(x for x in bpy.data.scenes if x.name.startswith('01 |'));bpy.context.preferences.filepaths.save_version=0
assert not(bpy.data.images or bpy.data.libraries or bpy.data.texts or bpy.utils.blend_paths() or any(x.library_weak_reference for x in bpy.data.user_map()))
bpy.ops.wm.save_as_mainfile(filepath=str(a.out.resolve()),compress=True,relative_remap=True);assert sha(src)==a.expected_sha
