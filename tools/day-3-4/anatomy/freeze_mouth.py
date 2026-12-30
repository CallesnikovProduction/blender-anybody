import bpy,json,sys,numpy as np,hashlib
from pathlib import Path
w=Path(__file__).parent;sys.path.insert(0,str(w));from mouth_geometry import apply_face,native,fingerprint,FACE
s=next(s for s in bpy.data.scenes if s.name.startswith('20 |'));bpy.context.window.scene=s;bpy.context.view_layer.update();P,T,mat,_=native(s.objects['D34 | '+FACE]);base=np.load(w/'native-features.npz');assert np.array_equal(P,base['face']) and np.array_equal(T,base['face_tri'])
c=json.loads((w/'mouth-pilot-plan.json').read_text())['replay'];c.update(native_fingerprint=fingerprint(P,T,mat),cap_m=.00091,min_area_ratio=.50,max_area_ratio=1.6,min_normal_dot=.94,max_local_angle_growth_deg=8.,minimum_crease_gain_deg=10.)
(w/'mouth-config.json').write_text(json.dumps(c,indent=2));r=apply_face(s,'D34',c);(w/'mouth-report.json').write_text(json.dumps(r,indent=2));print('NATIVE_MOUTH',r,flush=True)
bpy.context.preferences.filepaths.save_version=0;bpy.context.window.scene=next(s for s in bpy.data.scenes if s.name.startswith('01 |'));bpy.ops.wm.save_as_mainfile(filepath=str(w/'D34-Mouth-L1.blend'),compress=True)
