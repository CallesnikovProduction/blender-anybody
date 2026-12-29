"""Render three native old makeup modes on the identical camera. -- OUT"""
from pathlib import Path
import bpy,sys,json
out=Path(sys.argv[-1]).resolve();out.mkdir(parents=True,exist_ok=True)
s=next((x for x in bpy.data.scenes if x.name.startswith('03 | ORIGINAL D2B')),bpy.context.scene)
bpy.context.window.scene=s
s.camera=s.objects['three-quarter-left'];s.render.engine='CYCLES';s.cycles.samples=20;s.cycles.seed=17;s.cycles.use_denoising=False;s.render.resolution_x=380;s.render.resolution_y=435;s.render.resolution_percentage=100;s.render.threads_mode='FIXED';s.render.threads=2
def walk(x):
 yield x
 for c in x.children:yield from walk(c)
report={}
for idx,name in enumerate(('Reference D','Bare S2','Lashes + root liner'),1):
 vl=s.view_layers[name];bpy.context.window.view_layer=vl
 for v in s.view_layers:v.use=v==vl
 report[name]={'excluded':[k.collection.name for k in walk(vl.layer_collection) if k.exclude],'enabled_objects':[o.name for o in vl.objects if o.type not in ('LIGHT','CAMERA') and not o.hide_render and not any(c.hide_render for c in o.users_collection)]}
 s.render.filepath=str(out/('mode-%d.png'%idx));bpy.ops.render.render(write_still=True,layer=name)
(out/'layers.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
