"""Native isolated role artifact. Input/output explicitly different, SHA pinned."""
import bpy,sys,json,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from apply_craniofacial import apply_craniofacial,sha
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--scene',required=True);p.add_argument('--prefix',required=True);p.add_argument('--cfg',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);assert a.source.resolve()!=a.out.resolve() and not a.out.exists() and not a.report.exists() and sha(a.source)==a.expected_sha
bpy.ops.wm.open_mainfile(filepath=str(a.source),load_ui=False,use_scripts=False);scene=bpy.data.scenes[a.scene];bpy.context.window.scene=scene
res=apply_craniofacial(scene,a.prefix,json.loads(a.cfg.read_text()),1.);assert res['decision']=='PASS'
bpy.context.window.scene=next(s for s in bpy.data.scenes if s.name.startswith('01 |'));bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(a.out),compress=True,relative_remap=True);assert sha(a.source)==a.expected_sha
a.report.write_text(json.dumps(res,indent=2)+'\n');print('ACTUAL NATIVE PASS',res['state_count'],res['max_error_m'],sha(a.out))
