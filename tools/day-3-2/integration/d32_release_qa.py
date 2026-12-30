"""Cold native manifest gate for Scene 18, from the accepted Scene16 and exact trial witness.
Generate local witnesses with day-2-7/portrait_guard.py / day-2-5/groom_signature.py.
No source images, registration, or personal parameters in this script.
"""
import argparse,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('witness',type=Path);p.add_argument('--candidate-witness',type=Path,required=True)
p.add_argument('--candidate-groom',type=Path)
p.add_argument('--full',type=Path,required=True);p.add_argument('--compact',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
p.add_argument('--changed-role',action='append',default=[],help='Exact synthetic ocular role suffix that was accepted for the study.')
p.add_argument('--added-role',action='append',default=[],help='Exact additional synthetic role suffix, if independently inspected.')
a=p.parse_args();r=lambda name:json.loads((a.witness/name).read_text())
def s(d,n):return next(v for k,v in d['scenes'].items() if k.startswith(f'{n:02d} |'))
def rename(n):
 if n.startswith('D210 | '):return 'D32 | '+n[7:]
 if n.startswith('DAY-2-10 |'):return 'DAY-3-2 | Editable portrait and anterior ocular assembly'
 raise ValueError(n)
def is_ocular(role):
 return any(role.startswith(k) for k in ('Corneal shell ','Scleral volume ','Iris diaphragm ','Pupil baffle ','Optical axis ','Anterior chamber ','Limbal '))
allowed=set(a.changed_role);assert all(is_ocular(x) for x in allowed|set(a.added_role))
witness=json.loads(a.candidate_witness.read_text());cw=s(witness,18);summ=[];new=[]
for ed,fp in [('compact',a.compact),('full',a.full)]:
 old,fin=r(ed+'-prior.json'),r(ed+'-final.json')
 assert old['version']==fin['version']=='4.3.2' and old['active']==fin['active'] and fin['active'].startswith('01 |')
 assert len(old['scenes'])==17 and len(fin['scenes'])==18
 assert fin['resources']=={'images':0,'libraries':0,'texts':0,'paths':[],'weak_links':0}
 assert all(v==fin['scenes'][n] for n,v in old['scenes'].items()),'Historical scene delta'
 prior,cur=s(fin,16),s(fin,18);ob=prior['objects'];got=cur['objects']
 expected={rename(n) for n in ob if 'Experimental scleral cup' not in n}|{'D32 | '+x for x in a.added_role}
 assert set(got)==expected
 assert cur==cw,'Release new scene deviates from frozen tested native witness'
 changed=set()
 for name,src in ob.items():
  if 'Experimental scleral cup' in name:continue
  role=name[7:];dest=got[rename(name)]
  if src!=dest:
   assert role in allowed,(ed,role,'Unexpected nonocular change')
   changed.add(role)
 assert changed==allowed,(ed,'Role signature mismatch',changed,allowed)
 oldg,newg=r(ed+'-prior-groom.json'),r(ed+'-final-groom.json')
 assert all(newg[k]==v for k,v in oldg.items()),'Historical Curves changed'
 added={k:v for k,v in newg.items() if k not in oldg};assert set(added)=={rename(n) for n in oldg if n.startswith('D210 | ')}
 for n,v in oldg.items():
  if not n.startswith('D210 | '):continue
  dest=added[rename(n)]
  assert {k:q for k,q in dest.items() if k!='scenes'}=={k:q for k,q in v.items() if k!='scenes'}
  assert len(dest['scenes'])==1 and dest['scenes'][0].startswith('18 |')
 if a.candidate_groom:
  cg=json.loads(a.candidate_groom.read_text());assert all(cg[n]==v for n,v in added.items())
 new.append((cur,added))
 h=hashlib.sha256(fp.read_bytes()).hexdigest();summ.append({'edition':ed,'sha256':h,'bytes':fp.stat().st_size,'archives_exact':17,'accepted_changed_roles':sorted(changed),'added_roles':sorted(a.added_role),'same_candidate_witness':True,'historical_and_new_groom_exact':True,'external_resources':0})
assert new[0]==new[1],'Scene18 differs across editions'
a.out.write_text(json.dumps({'editions':summ,'same_scene18':True},indent=2,ensure_ascii=False)+'\n')
