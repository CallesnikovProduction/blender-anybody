"""Mark selected working portrait; preserve all prior archived scenes and exact source file."""
import argparse,hashlib,sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--look',choices=('absent','optional-off','optional-on'),required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath)
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(src)==a.expected_sha and not a.out.exists() and len(bpy.data.scenes)==33
s=next(x for x in bpy.data.scenes if x.name.startswith('33 |'))
s['scope']='Static editable portrait with independently preferred bounded hairstyle framing. Prior face anatomy and optical geometry preserved. No full realism or exact identity claim.'
s['selected_working_scene']=s.name
s['scope_history']='All 32 prior scenes retained, including historical working Scene28. No unsupported anatomy or optical reconstruction promoted.'
s['source_media']='No photographs, video or registration data embedded.'
s['static_contract']='Static native study, not animation/rig or 1:1 validation.'
if a.look!='absent':
  t=bpy.data.node_groups['D46 | Microfurrow and outdoor cosmetic film']
  eye=bpy.data.materials['D46 | Opaque ocular envelope - N2 tissue study'].node_tree
  value=float(a.look=='optional-on')
  t.nodes['D46 | Microfurrow relief / 0 = prior substrate'].outputs[0].default_value=value
  t.nodes['D46 | Outdoor rose powder / 0 = prior makeup'].outputs[0].default_value=value
  eye.nodes['D46 | Iris tissue density / 0 = accepted opaque eye'].outputs[0].default_value=value
  s['appearance_preset']='Optional localized appearance study; independent material controls permit zero = prior look. No physical aperture or skin texture claim.'
s['look_selection']=a.look
bpy.context.window.scene=next(x for x in bpy.data.scenes if x.name.startswith('01 |'))
bpy.context.preferences.filepaths.save_version=0
assert not(bpy.data.images or bpy.data.libraries or bpy.data.texts or bpy.utils.blend_paths() or any(x.library_weak_reference for x in bpy.data.user_map()))
bpy.ops.wm.save_as_mainfile(filepath=str(a.out.resolve()),compress=True,relative_remap=True)
assert sha(src)==a.expected_sha
