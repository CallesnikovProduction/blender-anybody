"""Write explicit working/held state to an isolated scene, preserving history."""
import argparse,hashlib,sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--decision',choices=('held-geometry','working-groom','held-baseline'),required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath)
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(src)==a.expected_sha and not a.out.exists()
assert len(bpy.data.scenes)==32
s=next(x for x in bpy.data.scenes if x.name.startswith('32 |'));prior=next(x for x in bpy.data.scenes if x.name.startswith('28 |'))
if a.decision=='held-geometry':
 assert 'D45 | Cranial vault and cervical support' not in s.objects
 for o in s.objects:
  if o.type=='CURVES':o.hide_render=True;o.hide_viewport=True
 for l in s.view_layers:
  if l.name=='Daylight | dressed study':l.name='Geometry only | Unbound groom hidden'
 s['scope']='Static face geometry study, not selected. Unbound groom disabled due to failed dependency clearance. Use prior S28 for working portrait.'
 s['scope_history']='All 31 archived scenes retained. Accepted skin/eye appearance preserved. Both held D43/D44 keys zero.'
elif a.decision=='working-groom':
 s['scope']='Bounded static groom correction on accepted S28 carrier. No identity or full realism claim.'
 s['scope_history']='All 31 archived scenes retained; unaccepted geometry and tissue not applied.'
else:
 s['scope']='Baseline control, no new visual improvement promoted. Use prior working S28.'
 s['scope_history']='All 31 archived scenes retained; isolated trials not promoted.'
s['selected_working_scene']=s.name if a.decision=='working-groom' else prior.name
s['source_media']='No photographs, video or registration data embedded.'
s['static_contract']='Editable static study; no animation, identity or 1:1 validation claim.'
bpy.context.window.scene=next(x for x in bpy.data.scenes if x.name.startswith('01 |'))
bpy.context.preferences.filepaths.save_version=0
assert not(bpy.data.images or bpy.data.libraries or bpy.data.texts or bpy.utils.blend_paths() or any(x.library_weak_reference for x in bpy.data.user_map()))
bpy.ops.wm.save_as_mainfile(filepath=str(a.out.resolve()),compress=True,relative_remap=True)
assert sha(src)==a.expected_sha
