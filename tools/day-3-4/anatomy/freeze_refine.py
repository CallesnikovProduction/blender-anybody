import bpy,json,sys
from pathlib import Path
w=Path(__file__).parent;sys.path.insert(0,str(w));from refine_lip_boundary import apply_boundary_refinement
s=next(s for s in bpy.data.scenes if s.name.startswith('20 |'));c=json.loads((w/'refine-config.json').read_text());r=apply_boundary_refinement(s,'D34',c);(w/'refine-report.json').write_text(json.dumps(r,indent=2));print('REFINE', {k:v for k,v in r.items() if k not in ('new_midpoints','original_to_children','split_original_triangles')},flush=True)
bpy.context.preferences.filepaths.save_version=0;bpy.context.window.scene=next(s for s in bpy.data.scenes if s.name.startswith('01 |'));bpy.ops.wm.save_as_mainfile(filepath=str(w/'D34-Mouth-L2.blend'),compress=True)
