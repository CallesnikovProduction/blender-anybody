"""Summarize model-only native reopen witnesses for two public-excluded portrait editions.
Run portrait_guard.py and groom_signature.py (earlier cycle utilities) independently
on both unchanged input editions and both released editions. No raw arrays are exported.
"""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--witness',type=Path,required=True)
p.add_argument('--compact',type=Path,required=True);p.add_argument('--full',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--support-witness',type=Path,help='Native portrait_guard JSON of separately accepted bare Scene 15 support.')
p.add_argument('--ocular-changed',action='store_true',help='Only if accepted ocular construction passed separate native gates.')
a=p.parse_args();q=a.witness
read=lambda f:json.loads(f.read_text()); summaries={};checks={}
for label,file in (('compact',a.compact),('full',a.full)):
 prior,final=(read(q/f'{label}-{n}.json') for n in ('prior','final'))
 assert prior['active']==final['active'] and final['active'].startswith('01 |')
 assert len(prior['scenes'])==14 and len(final['scenes'])==15
 assert prior['version']==final['version']=='4.3.2'
 assert final['resources']=={'images':0,'libraries':0,'texts':0,'paths':[],'weak_links':0}
 for k,v in prior['scenes'].items():
  assert v==final['scenes'][k],(label,k,'historical scene changed')
 sn=lambda d,n:next(v for k,v in d['scenes'].items() if k.startswith(f'{n:02d} |'))
 old,new=(sn(final,n) for n in (14,15));before,after=old['objects'],new['objects']
 for role in ('FaceFit and folded lid margins','Cranial vault and cervical support'):
  if role=='Cranial vault and cervical support' and a.support_witness:
   accepted=sn(read(a.support_witness),15)['objects']['D29 | '+role]
   assert accepted==after['D29 | '+role],(label,role,'not exact approved support')
   b,c=before['D28 | '+role],after['D29 | '+role]
   assert b['matrix']==c['matrix'] and b['materials']==c['materials']
   for key in ('vertices','triangle_count','geometry','attributes','uv','shape_keys','material_indices'):
    assert b['mesh'][key]==c['mesh'][key],(label,role,key,'topology contract')
  else:
   assert before['D28 | '+role]==after['D29 | '+role],(label,role,'protected exterior changed')
 eyes={}
 for role in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle'):
  for side in ('R','L'):
   name=f'{role} {side}';b=before['D28 | '+name];c=after['D29 | '+name]
   assert b['type']==c['type']=='MESH' and b['matrix']==c['matrix'],(label,name)
   eyes[name]=(b==c)
 assert a.ocular_changed or all(eyes.values()),(label,'ocular change not approved')
 oldg,newg=(read(q/f'{label}-{n}-groom.json') for n in ('prior','final'))
 for key,value in oldg.items():assert newg[key]==value,(label,key,'historical groom changed')
 additions={k:v for k,v in newg.items() if k not in oldg}
 assert all(all(s.startswith('15 |') for s in v['scenes']) for v in additions.values())
 assert not any(v['type']=='ARMATURE' for v in after.values())
 assert set(after)>= {'D29 | External pinna R','D29 | External pinna L','D29 | Bust underside closure'}
 assert any('Lashes' in k for k in additions) and any('Scalp' in k for k in additions)
 checks[label]=(new,additions)
 summaries[label]={
  'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'bytes':file.stat().st_size,
  'archived_scenes_exact':14,'active_B_preserved':True,'face_exact':True,'support_matches_approved_witness':bool(a.support_witness),'support_unchanged_from_14':not bool(a.support_witness),
  'prior_ocular_components_exact':eyes,'historical_curve_datablocks_exact':len(oldg),
  'new_native_groom':{k:{'curves':v['curves'],'points':v['points']} for k,v in additions.items()},
  'external_resources':0}
assert checks['compact']==checks['full'],'Scene 15 or new groom data differ between editions'
a.out.write_text(json.dumps({'editions':summaries,'same_Scene15_exact_native_witness':True},indent=2,ensure_ascii=False)+'\n')
