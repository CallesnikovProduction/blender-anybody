"""Validate preserved historical contracts and the approved exterior of an ocular experiment.
Its JSON inputs must come from the same version of native Blender portrait_guard.py.
This tool emits summarized model-only scope; no raw vertex coordinates or source images.
"""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--witness',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
p.add_argument('--compact-only',action='store_true');p.add_argument('--allow-scleral-internal-change',action='store_true',help='Only for a separately approved and externally compared bounded repair')
a=p.parse_args();read=lambda f:json.loads(f.read_text());q=a.witness;d=a.assets;summary={};probes={}
for label in ('geometry',) if a.compact_only else ('geometry','full'):
 prior=read(q/(label+'-prior.json'));new=read(q/(label+'-final.json'))
 assert prior['active']==new['active'] and new['active'].startswith('01 |')
 assert len(prior['scenes'])==13 and len(new['scenes'])==14; assert new['version']=='4.3.2'
 assert new['resources']=={'images':0,'libraries':0,'texts':0,'paths':[],'weak_links':0}
 for k,v in prior['scenes'].items():
  see=new['scenes'][k];assert v==see,(label,k,[x for x in v if v[x]!=see[x]])
 old,work=(next(v for k,v in new['scenes'].items() if k.startswith(str(n)+' |')) for n in (13,14));before=old['objects'];after=work['objects'];probes[label]=work
 assert not any(v['type'] in {'ARMATURE','CURVES'} for v in after.values())
 face=('FaceFit and folded lid margins','Cranial vault and cervical support'); optical=tuple(f'{p} {s}' for s in ('L','R') for p in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle'))
 for name in face:
  u,v=(D[f'{p} | {name}'] for D,p in ((before,'D27'),(after,'D28')));assert u==v,name
 roles={}
 for name in optical:
  part=name.rsplit(' ',1)[0];u,v=(D[f'{p} | {name}'] for D,p in ((before,'D27'),(after,'D28')))
  oldm,newm=u['mesh'],v['mesh']
  assert u['matrix']==v['matrix'],name
  for key in ('vertices','triangle_count','geometry','attributes'):
   assert oldm[key]==newm[key],(name,key)
  if part=='Scleral volume' and not a.allow_scleral_internal_change:
   assert oldm==newm,name
  else:
   assert oldm['world']!=newm['world'],(name,'unchanged interior')
  if part=='Iris diaphragm':assert 'D28_OPTICAL_UV' in newm['uv']
  if part=='Pupil baffle':assert u['materials']==v['materials']
  if part=='Corneal shell':assert len(v['materials'])==3
  roles[name]={'position_changed':oldm['world']!=newm['world'],'topology_preserved':True,'material_changed':u['materials']!=v['materials']}
 file=d/f'ocular-{label}.blend'; sha=hashlib.sha256(file.read_bytes()).hexdigest()
 summary[label]={'sha256':sha,'bytes':file.stat().st_size,'archived_scene_contracts':13,'b_active':True,'face_lids_skin_and_crown_exact':True,
 'same_unambiguous_technical_scope':roles,'no_libraries_media_scripts_or_external_paths':True}
if not a.compact_only:
 assert probes['geometry']==probes['full'],'Both native editions must hold the same Scene 14'
 old,new=[read(q/f'groom-{k}.json') for k in ('prior','final')];assert old==new
 summary['full_historic_groom_counts_unchanged']={k:v['curves'] for k,v in old.items()}
 summary['same_scene14_exact_geometry_and_appearance_across_both']=True
a.out.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
