import bpy,sys,numpy as np,argparse
p=argparse.ArgumentParser();p.add_argument('--scene-index',type=int,required=True);p.add_argument('--objects',nargs='+',required=True);p.add_argument('--out',required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);s=next(s for s in bpy.data.scenes if s.name.startswith(f'{a.scene_index:02d} |')); bpy.context.window.scene=s; deps=bpy.context.evaluated_depsgraph_get();out={}
for i,n in enumerate(a.objects):
 o=s.objects[n].evaluated_get(deps);m=o.to_mesh();m.calc_loop_triangles();out[f'v{i}']=np.array([o.matrix_world@v.co for v in m.vertices]);out[f't{i}']=np.array([t.vertices[:] for t in m.loop_triangles]);out[f'mat{i}']=np.array([m.polygons[t.polygon_index].material_index for t in m.loop_triangles]);o.to_mesh_clear()
np.savez_compressed(a.out,**out)
