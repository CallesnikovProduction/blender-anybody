"""Mark unified editable research scene and its selected working control."""
import argparse,hashlib,sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--accepted',action='store_true');a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
src=Path(bpy.data.filepath);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(src)==a.expected_sha and not a.out.exists() and len(bpy.data.scenes)==30
s=next(x for x in bpy.data.scenes if x.name.startswith('30 |'));prior=next(x for x in bpy.data.scenes if x.name.startswith('28 |'))
o=s.objects['D43 | FaceFit and folded lid margins'];assert 'D43 | Cranial vault and cervical support' not in s.objects
k=o.data.shape_keys.key_blocks;assert k['D43 | Unified mandibular continuity study'].value==1
assert k['D36 | Neutral tissue continuity'].value==1 and k['D36 | Gentle purse • static pose'].value==0
for g in s.objects:
    if g.type!='CURVES':continue
    assert g.get('d43_attachment_carrier')==o.name
    g['attachment_contract']='Unified native ordered parent triangle and barycentric anchor (owner zero); inherited local-frame offset or inset. Tested static attachment, no dynamic bind.'
    if 'attachment_face_sha256'in g:
        g['d43_prior_attachment_face_sha256']=g['attachment_face_sha256'];del g['attachment_face_sha256']
s['scope']='Unified native surface control and editable mandibular field. '+('Selected bounded static change.' if a.accepted else 'Experiment, not promoted to working portrait.')
s['scope_history']='All 29 historical scenes retained. S28 prior working portrait; S29 prior experiment; S30 key zero is unified automatic-normal topology control.'
s['selected_working_scene']=s.name if a.accepted else prior.name
s['static_contract']='Real welded carrier and native reversible static key, no custom normals or identity/dynamic rig claim.'
bpy.context.window.scene=next(x for x in bpy.data.scenes if x.name.startswith('01 |'));bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(a.out),compress=True,relative_remap=True)
assert sha(src)==a.expected_sha
