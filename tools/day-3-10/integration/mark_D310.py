"""Label the selected static scene without altering native geometry or materials."""
import argparse,hashlib,sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--selected',choices=('lip-only','experimental'),required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath);sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(src)==a.expected_sha and not a.out.exists() and len(bpy.data.scenes)==26
s=next(s for s in bpy.data.scenes if s.name.startswith('26 |'))
obj=s.objects['D310 | FaceFit and folded lid margins'];k=obj.data.shape_keys.key_blocks
assert k['D36 | Neutral tissue continuity'].value==1 and k['D36 | Gentle purse • static pose'].value==0 and len(k)==5
s['scope']='Regional optional lip pigment only; S25 native anatomy, optics and groom retained.'
s['scope_history']='ARCHIVE: S25 is exact rollback; two upper-lid trials rejected by dependent lash gate, brow direction trial not adopted.'
s['selected_working_scene']=s.name if a.selected=='lip-only' else next(v.name for v in bpy.data.scenes if v.name.startswith('25 |'))
s['static_eye_contract']='Prior S25 eye and attached lashes retained without change. No dynamic claim.'
bpy.context.window.scene=next(x for x in bpy.data.scenes if x.name.startswith('01 |'));bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(a.out),compress=True,relative_remap=True)
assert sha(src)==a.expected_sha
