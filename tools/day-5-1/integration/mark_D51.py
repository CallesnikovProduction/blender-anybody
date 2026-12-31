"""Mark the held, editable native surface study. Keep historical visual and engineering selections."""
import bpy,hashlib,sys,argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
src=Path(bpy.data.filepath);sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
assert sha(src)==a.expected_sha and not a.out.exists() and len(bpy.data.scenes)==37
s=next(x for x in bpy.data.scenes if x.name.startswith('37 |'))
vis=next(x for x in bpy.data.scenes if x.name.startswith('35 |'));eng=next(x for x in bpy.data.scenes if x.name.startswith('36 |'))
s.name='37 | Whole portrait • Optional orbital surface study'
g=bpy.data.node_groups['D51 | External orbital film over inherited tissue'];k=g.nodes['D51 | Orbital particulate film / 0 = inherited look'];k.outputs[0].default_value=0.0
s['scope']='Optional external orbital makeup film, default zero (inherited look). Visual preference not demonstrated. Geometry is unchanged from S36.'
s['selected_working_scene']=vis.name;s['selected_engineering_scene']=eng.name
s['scope_history']='All 36 prior scenes retained; anatomy and distal-groom experiment not integrated.'
s['technical_scope']='Inherited closed native outer ocular representation. No visual optical repair claimed.'
s['source_media']='No photographs, video or registration data embedded.'
s['static_contract']='Static native study, not animation, identity validation, or calibrated anatomy.'
bpy.context.window.scene=next(x for x in bpy.data.scenes if x.name.startswith('01 |'));bpy.context.preferences.filepaths.save_version=0
assert not(bpy.data.images or bpy.data.libraries or bpy.data.texts or bpy.utils.blend_paths() or any(x.library_weak_reference for x in bpy.data.user_map()))
bpy.ops.wm.save_as_mainfile(filepath=str(a.out.resolve()),compress=True,relative_remap=True)
assert sha(src)==a.expected_sha
