"""Write a *separate* native proof state of an approved editable portrait.
Single bounded native Makeup master control; no geometry or reference input.
Do not overwrite source or change other node values. Blender 4.3.x.
"""
import argparse,hashlib,sys,json
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--expected-sha',required=True);p.add_argument('--out',required=True,type=Path);p.add_argument('--prefix',default='D33');p.add_argument('--value',required=True,type=float);p.add_argument('--report',type=Path);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath).resolve();out=a.out.resolve()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(src)==a.expected_sha and src!=out and not out.exists() and 0<=a.value<=1
assert not a.report or not a.report.exists()
g=bpy.data.node_groups.get(a.prefix+' | Makeup and tissue controls');assert g and g.get('D33_surface_controls')
key='00 Makeup master / 0 = base tissue';n=g.nodes.get(key);assert n and n.bl_idname=='ShaderNodeValue' and len(n.outputs)==1
before=float(n.outputs[0].default_value);n.outputs[0].default_value=a.value;assert abs(n.outputs[0].default_value-a.value)<1e-6
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True,relative_remap=True)
assert sha(src)==a.expected_sha
if a.report:a.report.write_text(json.dumps({'source_sha':a.expected_sha,'proof_sha':sha(out),'control':key,'before':before,'after':a.value},indent=2)+'\n')
