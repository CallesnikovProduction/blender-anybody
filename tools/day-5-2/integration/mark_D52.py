"""Describe the selected isolated static study without modifying historical scenes."""
import bpy,hashlib,sys,argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--selection',choices=('geometry','material','both','hold'),required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
src=Path(bpy.data.filepath);sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
assert sha(src)==a.expected_sha and not a.out.exists() and len(bpy.data.scenes)==38
s=next(x for x in bpy.data.scenes if x.name.startswith('38 |'))
vis=next(x for x in bpy.data.scenes if x.name.startswith('35 |'));eng=next(x for x in bpy.data.scenes if x.name.startswith('36 |'))
s.name='38 | Whole portrait • Face framing study'
m=bpy.data.materials.get('D52 | Rooted optical lock pigment • melanin')
if m is not None:
    control=m.node_tree.nodes['D52 | Physical strand absorption / 0 = inherited hair']
    control.outputs[0].default_value=0.0 if a.selection=='hold' else 1.0
s['scope']='Static, editable whole portrait framing study. Selection: '+a.selection+'. No claim of exact appearance or animation acceptance.'
s['selected_working_scene']=s.name if a.selection!='hold' else vis.name
s['selected_engineering_scene']=eng.name
s['scope_history']='All 37 prior scenes retained. The former visual and engineering controls remain available.'
s['technical_scope']='Inherited closed native outer ocular representation. No visual optical repair claimed.'
s['source_media']='No photographs, video, or registration data embedded.'
s['static_contract']='Static native study, not animation, identity validation, or calibrated anatomy.'
bpy.context.window.scene=next(x for x in bpy.data.scenes if x.name.startswith('01 |'));bpy.context.preferences.filepaths.save_version=0
assert not(bpy.data.images or bpy.data.libraries or bpy.data.texts or bpy.utils.blend_paths() or any(x.library_weak_reference for x in bpy.data.user_map()))
bpy.ops.wm.save_as_mainfile(filepath=str(a.out.resolve()),compress=True,relative_remap=True)
assert sha(src)==a.expected_sha
