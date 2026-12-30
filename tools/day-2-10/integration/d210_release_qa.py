"""Compare native witnesses for an isolated 16-scene release against the exact 15-scene prior.
Inputs are local JSON from the prior portrait_guard/groom_signature tools. No reference data.
A changed role must be approved separately with its exact native trial witness.
"""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--witness',required=True,type=Path);p.add_argument('--compact',required=True,type=Path);p.add_argument('--full',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
p.add_argument('--geometry-role',action='append',default=[],help='Approved native geometry delta, exact synthetic role suffix (after D210 |).');p.add_argument('--material-role',action='append',default=[],help='Approved localized material delta only, exact synthetic suffix.')
p.add_argument('--groom-witness',type=Path,help='Native groom_signature JSON of exactly selected C1 trial.')
p.add_argument('--cup-experiment-witness',type=Path,help='Cold native portrait_guard JSON of verified standalone guarded cup scene16.')
p.add_argument('--groom-restyled',action='store_true',help='Approved static scalp position update, paired native carrier gate verified separately.')
a=p.parse_args();read=lambda f:json.loads(f.read_text());q=a.witness; summaries={};checks={}
sc=lambda d,n:next(v for k,v in d['scenes'].items()if k.startswith(f'{n:02d} |'))
for label,file in [('compact',a.compact),('full',a.full)]:
 prior,final=[read(q/f'{label}-{n}.json') for n in ('prior','final')]
 assert prior['active']==final['active'] and final['active'].startswith('01 |')
 assert len(prior['scenes'])==15 and len(final['scenes'])==16 and final['version']=='4.3.2'
 assert final['resources']=={'images':0,'libraries':0,'texts':0,'paths':[],'weak_links':0}
 for k,v in prior['scenes'].items():assert v==final['scenes'][k],(label,k,'historical contract changed')
 before,after=[sc(final,n)['objects'] for n in (15,16)]
 roles={k[6:] for k in before if k.startswith('D29 | ')}
 expected={'D210 | '+r for r in roles}
 if a.cup_experiment_witness:
  candidate=sc(read(a.cup_experiment_witness),16)['objects']
  for side in ('R','L'):
   alt='D210 | Experimental scleral cup '+side;expected.add(alt)
   assert after[alt]==candidate['D210 | Scleral volume '+side],(label,side,'optional cup not exact native witness')
 assert set(after)==expected
 changed_geom=[];changed_mat=[]
 for role in roles:
  b,c=before['D29 | '+role],after['D210 | '+role]
  assert b['type']==c['type'] and b['hide_render']==c['hide_render'] and b['hide_viewport']==c['hide_viewport']
  if b['type'] in ('CAMERA','LIGHT'):continue
  assert b['matrix']==c['matrix'],(label,role,'transform changed')
  if b['materials']!=c['materials']:
   assert role in a.material_role,(label,role,'unexpected material delta');changed_mat.append(role)
  if b['type']=='MESH':
   bM,cM=b['mesh'],c['mesh']
   assert bM.keys()==cM.keys()
   if bM['material_indices']!=cM['material_indices']:
    assert role in a.material_role,(label,role,'unexpected per-face material assignment')
   gkeys=set(bM)-{'material_indices'}
   if any(bM[k]!=cM[k] for k in gkeys):
    assert role in a.geometry_role,(label,role,'unexpected mesh delta')
    # Only separately approved coordinate/normal edits within unchanged topology.
    for key in ('vertices','triangle_count','geometry','attributes','uv','shape_keys'):
     assert bM[key]==cM[key],(label,role,key)
    changed_geom.append(role)
  elif role not in a.material_role:
   for key in ('type','matrix','materials','hide_render','hide_viewport'):assert b[key]==c[key]
 assert set(changed_geom)==set(a.geometry_role),(label,'approved geometry not in release')
 assert set(changed_mat)==set(a.material_role),(label,'approved material not in release')
 oldg,newg=[read(q/f'{label}-{n}-groom.json') for n in ('prior','final')]
 for name,v in oldg.items():assert newg[name]==v,(label,name,'prior Curve changed')
 added={k:v for k,v in newg.items() if k not in oldg}
 assert set(added)=={'D210 | '+r+' • strand groom' for r in ('Scalp','Lashes','Brows')}
 if a.groom_witness:
  chosen=read(a.groom_witness)
  for name,v in added.items():assert v==chosen[name],(label,name,'selected groom witness mismatch')
 for role in ('Scalp','Lashes','Brows'):
  old=oldg[f'D29 | {role} • strand groom'];new=added[f'D210 | {role} • strand groom']
  assert old['matrix']==new['matrix'] and old['curves']==new['curves'] and old['points']==new['points']
  assert new['scenes']==[next(k for k in final['scenes'] if k.startswith('16 |'))]
  for k,v in old['attributes'].items():
   if role=='Scalp' and a.groom_restyled and k=='position':assert v[:3]==new['attributes'][k][:3] and v[3]!=new['attributes'][k][3]
   else:assert v==new['attributes'][k],(label,role,k)
 checks[label]=(sc(final,16),added)
 summaries[label]={'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'bytes':file.stat().st_size,'archived_scenes_exact':15,'active_B_preserved':True,'changed_native_geometry_roles':sorted(changed_geom),'changed_local_material_roles':sorted(changed_mat),'scalp_controls_restylized':a.groom_restyled,'optional_guarded_cup_exact':bool(a.cup_experiment_witness),'selected_groom_exact_witness':bool(a.groom_witness),'previous_curves_exact':len(oldg),'new_groom':{n:{'count':v['curves'],'controls':v['points']}for n,v in added.items()},'external_resources':0}
assert checks['compact']==checks['full'],'Scene 16 or Curves differ across editions'
a.out.write_text(json.dumps({'editions':summaries,'same_Scene16_exact_native_witness':True},ensure_ascii=False,indent=2)+'\n')
