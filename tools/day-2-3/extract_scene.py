"""Read-only world-space evaluated triangle extraction for B and C in project scenes."""
import bpy,sys,json,argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--out',required=True,type=Path)
p.add_argument('--variant',required=True)
p.add_argument('--body',nargs=2,required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);a.out.mkdir(parents=True,exist_ok=True)
s=bpy.context.scene
d=bpy.context.evaluated_depsgraph_get()
bundle={}; meta={'scene':s.name, 'variant':a.variant,'axis_x_right_in_front_reference':True,'objects':[]}
for n,tag in zip(a.body,['face','support']):
 obj=s.objects.get(n)
 if obj is None or obj.type!='MESH':raise ValueError((s.name,n))
 e=obj.evaluated_get(d);m=e.to_mesh()
 try:
  m.calc_loop_triangles()
  V=np.asarray([tuple(e.matrix_world@v.co) for v in m.vertices]);T=np.asarray([tuple(t.vertices) for t in m.loop_triangles],dtype=np.int32)
  keys=[(k.name,float(k.value)) for k in obj.data.shape_keys.key_blocks] if obj.data.shape_keys else []
  meta['objects'].append(dict(name=n,tag=tag,vertices=len(V),triangles=len(T),orig_render_hidden=obj.hide_render,shape_keys=keys))
  bundle[tag]=V;bundle[tag+'_tris']=T
 finally:e.to_mesh_clear()
np.savez_compressed(a.out/(a.variant+'.npz'),**bundle)
(a.out/(a.variant+'-geometry.json')).write_text(json.dumps(meta,indent=2))
