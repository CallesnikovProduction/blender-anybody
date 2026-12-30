import bpy,sys,json,hashlib
from pathlib import Path
w=Path(__file__).parent;sys.path.insert(0,str(w));from perioral_geometry import apply_perioral,set_perioral_variant
s=next(s for s in bpy.data.scenes if s.name.startswith('21 |'));plan=json.loads((w/'perioral-plan.private.json').read_text());r=apply_perioral(s,'D35',plan,'P0');(w/'perioral-native-report.json').write_text(json.dumps(r,indent=2));print('PERIORAL_NATIVE_GATE',r,flush=True)
bpy.context.preferences.filepaths.save_version=0;B=next(x for x in bpy.data.scenes if x.name.startswith('01 |'));bpy.context.window.scene=B;bpy.ops.wm.save_as_mainfile(filepath=str(w/'D35-Perioral-P0.blend'),compress=True);set_perioral_variant(s,'D35','P1');bpy.context.window.scene=B;bpy.ops.wm.save_as_mainfile(filepath=str(w/'D35-Perioral-P1.blend'),compress=True)
