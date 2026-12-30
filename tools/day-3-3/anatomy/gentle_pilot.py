import bpy,sys,json,numpy as np
from pathlib import Path
w=Path(__file__).parent;sys.path.insert(0,str(w))
from lower_gentle import prepare_lower,validate_lower
s=next(s for s in bpy.data.scenes if s.name.startswith('19 |'));bpy.context.window.scene=s;bpy.context.view_layer.update();c=json.loads((w/'lower-gentle-config.json').read_text())
p,sk,lip=prepare_lower(s,'D33',c);Q,r=validate_lower(p,sk,lip,c)
(w/'gentle-pilot.json').write_text(json.dumps(r,indent=2));np.savez_compressed(w/'gentle-pilot.npz',face=Q[0],support=Q[1],face_delta=p['field'][0],support_delta=p['field'][1])
print({k:v for k,v in r.items() if not k.endswith('cranial')},flush=True);assert not r['errors']
