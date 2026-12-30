import bpy,sys,json,numpy as np
from pathlib import Path
w=Path(__file__).parent;sys.path.insert(0,str(w))
from cranial_mass import prepare,validate
s=next(s for s in bpy.data.scenes if s.name.startswith('19 |'));bpy.context.window.scene=s;bpy.context.view_layer.update();c=json.loads((w/'cranial-config.json').read_text())
p=prepare(s,'D33',c);Q,r=validate(p,c)
(w/'cranial-pilot.json').write_text(json.dumps(r,indent=2));np.savez_compressed(w/'cranial-pilot.npz',face=Q[0],support=Q[1],face_delta=p['field'][0],support_delta=p['field'][1])
print({k:v for k,v in r.items() if not k.endswith('cranial')},flush=True)
for k in ('old_cranial','new_cranial'):print(k,{z:v for z,v in r[k].items() if not z.startswith('top_') or z.endswith('2mm') or z.endswith('5mm')},flush=True)
assert not r['errors']
