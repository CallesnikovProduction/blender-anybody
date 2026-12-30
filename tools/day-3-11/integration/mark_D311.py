"""Label only the audited S27 selection; do not mutate geometry or appearance."""
import argparse,hashlib,sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--accepted',nargs='*',choices=('lip','under','nose','lashes','hair'),default=[]);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath);sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(src)==a.expected_sha and not a.out.exists() and len(bpy.data.scenes)==27
s=next(s for s in bpy.data.scenes if s.name.startswith('27 |'));o=s.objects['D311 | FaceFit and folded lid margins'];k=o.data.shape_keys.key_blocks
assert k['D36 | Neutral tissue continuity'].value==1 and k['D36 | Gentle purse • static pose'].value==0
names=set(a.accepted);fields={'under':'D311 | Infraorbital soft support','nose':'D311 | Exterior nasal shoulder continuity'}
assert all((key in k)==(role in names) for role,key in fields.items())
assert len(k)==5+sum(role in names for role in fields)
for role,key in fields.items():
 if role in names:assert k[key].value==1
s['scope']='Selected static component studies: '+', '.join(a.accepted)+'. No likeness or full optical/dynamic acceptance claimed.'
s['scope_history']='ARCHIVE: S25 is exact accepted prior control; S26 is a non-promoted regional pigment study. All 26 historic scenes remain intact.'
s['selected_working_scene']=s.name if a.accepted else next(v.name for v in bpy.data.scenes if v.name.startswith('25 |'))
s['static_contract']='Preserve existing native optical payload; selected anatomy fields have fixed eyelid/groom hosts, independent shape-key controls. No new animation rig.'
bpy.context.window.scene=next(x for x in bpy.data.scenes if x.name.startswith('01 |'));bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(a.out),compress=True,relative_remap=True)
assert sha(src)==a.expected_sha
