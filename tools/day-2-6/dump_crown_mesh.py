"""Export only the evaluated synthetic face and support used for local section graphics; no reference overlays."""
import argparse,sys
from pathlib import Path
import bpy,numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--scene-index',type=int,required=True)
p.add_argument('--face',required=True);p.add_argument('--support',required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);a.out.mkdir(parents=True,exist_ok=True)
scene,=[s for s in bpy.data.scenes if s.name.startswith(f'{a.scene_index:02d} |')];bpy.context.window.scene=scene
bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get()
for label,role in [('face',a.face),('support',a.support)]:
 o=scene.objects[role].evaluated_get(deps);m=o.to_mesh()
 try:
  m.calc_loop_triangles();P=np.array([list(o.matrix_world@x.co) for x in m.vertices]);T=np.array([tuple(x.vertices) for x in m.loop_triangles]);np.savez_compressed(a.out/(label+'.npz'),v=P,f=T)
 finally:o.to_mesh_clear()
