"""Set explicit acceptance and research state for isolated portrait scene, not a similarity claim."""
import argparse, hashlib, sys
from pathlib import Path
import bpy

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--expected-sha',required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--decision',choices=('held-anatomy','selected-bounded','held-component'),required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
src=Path(bpy.data.filepath)
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(src)==a.expected_sha and not a.out.exists()
assert len(bpy.data.scenes)==31
s=next(x for x in bpy.data.scenes if x.name.startswith('31 |'))
prior=next(x for x in bpy.data.scenes if x.name.startswith('28 |'))
o=s.objects['D44 | FaceFit and folded lid margins']
if a.decision=='held-anatomy':
    assert 'D44 | Craniofacial plane articulation study' in o.data.shape_keys.key_blocks
    assert o.data.shape_keys.key_blocks['D43 | Unified mandibular continuity study'].value==0
    assert o.data.shape_keys.key_blocks['D44 | Craniofacial plane articulation study'].value==1
    assert 'D44 | Cranial vault and cervical support' not in s.objects
    s['scope']='Reversible whole-plane anatomical experiment; not promoted. Prior S28 remains working.'
    s['scope_history']='All 30 historic scenes retained. C1 held at zero. New M1 field is below visual acceptance threshold.'
else:
    assert 'D44 | Cranial vault and cervical support' in s.objects
    s['scope']='Bounded static portrait components on accepted S28 control; not an identity claim.'
    s['scope_history']='All 30 historic scenes retained. No unpromoted unified topology or anatomical deformation inherited.'
s['selected_working_scene']=s.name if a.decision=='selected-bounded' else prior.name
s['source_media']='No photographs, video or registration data in file.'
s['static_contract']='Editable static geometry/material/groom study. No animation, identity or 1:1 validation claim.'
bpy.context.window.scene=next(x for x in bpy.data.scenes if x.name.startswith('01 |'))
bpy.context.preferences.filepaths.save_version=0
assert not (bpy.data.images or bpy.data.libraries or bpy.data.texts or bpy.utils.blend_paths() or any(x.library_weak_reference for x in bpy.data.user_map()))
bpy.ops.wm.save_as_mainfile(filepath=str(a.out),compress=True,relative_remap=True)
assert sha(src)==a.expected_sha
