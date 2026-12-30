import argparse,copy,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('witness',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--require-shape',action='store_true');a=p.parse_args();r=lambda name:json.loads((a.witness/name).read_text());defects=[];new=[]
def s(d,n):return next(v for k,v in d['scenes'].items() if k.startswith(f'{n:02d} |'))
def rename(n):
 if n.startswith('D210 | '):return 'D31 | '+n[7:]
 if n.startswith('DAY-2-10 |'):return 'DAY-3-1 | Editable facial and ocular assembly'
 raise ValueError(n)
allowed={'FaceFit and folded lid margins','Cranial vault and cervical support'}
for key in ('compact','full'):
 old,fin=r(key+'-prior.json'),r(key+'-final.json');assert old['version']==fin['version']=='4.3.2' and old['active']==fin['active'] and fin['active'].startswith('01 |');assert len(old['scenes'])==16 and len(fin['scenes'])==17;assert fin['resources']=={'images':0,'libraries':0,'texts':0,'paths':[],'weak_links':0};assert all(v==fin['scenes'][n] for n,v in old['scenes'].items());prior,nexts=s(fin,16),s(fin,17);aobj,bobj=prior['objects'],nexts['objects'];assert {rename(n) for n in aobj}==set(bobj);changed=[]
 for n,v in aobj.items():
  got=bobj[rename(n)];role=n[7:]
  if role not in allowed:assert v==got,(key,n,'unexpected component delta');continue
  assert {k:v[k] for k in v if k!='mesh'}=={k:got[k] for k in got if k!='mesh'}
  x,y=v['mesh'],got['mesh'];assert x.keys()==y.keys();assert all(x[k]==y[k] for k in x if k not in ('local','world','normals','shape_keys')),(key,n,'topology/UV/material change')
  assert all(y['shape_keys'].get(k)==v for k,v in x['shape_keys'].items()),(key,n,'prior shape key changed')
  if x['world']!=y['world']:changed.append(role)
 if a.require_shape:assert changed,'Missing actual geometry delta'
 assert set(nexts['view_layers'])-set(prior['view_layers'])=={'Daylight | scalp off (face groom)'} and set(prior['view_layers'])<=set(nexts['view_layers'])
 open_layer=nexts['view_layers']['Daylight | scalp off (face groom)'];dressed=nexts['view_layers']['Daylight | dressed study'];assert open_layer[:2]==[False,dressed[1]]
 assert sorted(tuple(q) for q in open_layer[2])==sorted((n,True if n=='D31 | Scalp • native groom' else v) for n,v in dressed[2]),'Scalp-only visibility invalid'
 for k,v in prior['view_layers'].items():assert v[:2]==nexts['view_layers'][k][:2] and sorted((rename(n),x) for n,x in v[2])==sorted(tuple(q) for q in nexts['view_layers'][k][2])
 og,ng=r(key+'-prior-groom.json'),r(key+'-final-groom.json');assert all(ng[n]==v for n,v in og.items());added={n:v for n,v in ng.items() if n not in og};assert set(added)=={rename(n) for n in og if n.startswith('D210 | ')}
 for n,v in og.items():
  if not n.startswith('D210 | '):continue
  got=added[rename(n)];assert {k:q for k,q in v.items() if k!='scenes'}=={k:q for k,q in got.items() if k!='scenes'}
  assert len(got['scenes'])==1 and got['scenes'][0].startswith('17 |')
 new.append((nexts,added));defects.append({'edition':key,'archives_exact':16,'changed_mesh_roles':changed,'prior_and_new_groom_exact':True,'external_resources':0})
assert new[0]==new[1],'Scene17 differs across editions';a.out.write_text(json.dumps({'editions':defects,'same_scene17':True},indent=2)+'\n')
