"""Set a single relative shape key in a loaded scene for diagnostic rendering.
The on-disk input, camera, light and native scene remain unmodified."""
import os,hashlib,json
import bpy,numpy as np
from pathlib import Path
scene_no=int(os.environ['D37_STATE_SCENE']);prefix=os.environ['D37_STATE_PREFIX'];name=os.environ['D37_STATE_KEY'];value=float(os.environ['D37_STATE_VALUE']);assert value in (0.,.25,.5,.75,1.)
s=next(s for s in bpy.data.scenes if s.name.startswith(f'{scene_no:02d} |'));bpy.context.window.scene=s;o=s.objects[prefix+' | FaceFit and folded lid margins'];assert set(o.users_scene)=={s} and o.data.users==1
k=o.data.shape_keys.key_blocks[name];assert k.relative_key==o.data.shape_keys.key_blocks[0] and abs(k.value-float(os.environ.get('D37_STATE_EXPECTED','0')))<1e-8;k.value=value;bpy.context.view_layer.update();ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=ev.to_mesh();a=np.array([tuple(v.co) for v in m.vertices],dtype='<f4');ev.to_mesh_clear()
print('D37_STATE',json.dumps({'source_sha':hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest(),'key':k.name,'value':k.value,'eval_coords':hashlib.sha256(a.tobytes()).hexdigest()}),flush=True)
