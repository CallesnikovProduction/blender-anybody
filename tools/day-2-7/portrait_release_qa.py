"""Compare native witness files for exact archive and report only checked model-level differences."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--deliveries',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
p.add_argument('--gaze',action='store_true');p.add_argument('--optic',action='store_true');p.add_argument('--only-geometry',action='store_true')
a=p.parse_args();Q,D=a.inputs,a.deliveries; load=lambda p:json.loads(p.read_text());results={}; compare={}
allowed=('FaceFit and folded lid margins','Cranial vault and cervical support',*(f'{p} {s}' for p in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle') for s in ('R','L')))
for flavor in ('geometry',) if a.only_geometry else ('geometry','full'):
 base,ver=[load(Q/(x+'.json')) for x in (flavor+'-prior',flavor+'-delivery')]
 src=D/f'portrait-{flavor}.blend'
 assert len(base['scenes'])==12 and len(ver['scenes'])==13 and base['active']==ver['active'] and ver['active'].startswith('01 |')
 assert ver['resources']=={'images':0,'libraries':0,'texts':0,'paths':[],'weak_links':0}
 for scene,d in base['scenes'].items():
  actual=ver['scenes'][scene]; assert actual==d,(scene,[k for k in d if d[k]!=actual[k]])
 old,now=[next(x for k,x in ver['scenes'].items() if k.startswith(str(y)+' |')) for y in (12,13)]
 assert not any(x['type'] in ('CURVES','ARMATURE') for x in now['objects'].values())
 compare[flavor]=now
 expect_gaze={f'{part} {s}' for part in ('Iris diaphragm','Pupil baffle') for s in ('R','L')} if a.gaze else set()
 expect_mat=set(allowed[:2])|({f'Iris diaphragm {s}' for s in ('R','L')} if a.optic else set())
 rows={'modified_meshes':[],'modified_material_objects':[],'exact_outer_contact_objects':[]}
 for name in allowed:
  x=old['objects']['D26 | '+name];y=now['objects']['D27 | '+name]
  assert x['matrix']==y['matrix'] and x['type']==y['type'] and y['type']=='MESH'
  g,h=x['mesh'],y['mesh'];assert all(g[k]==h[k] for k in ('vertices','triangle_count','geometry','uv','attributes','material_indices'))
  if name in expect_gaze:
   assert g['world']!=h['world'] and set(h['shape_keys'])=={'Basis','D27 | Common target'},name
   rows['modified_meshes'].append(name)
  else:
   assert g==h,name;rows['exact_outer_contact_objects'].append(name)
  if name in expect_mat:
   assert x['materials']!=y['materials'];rows['modified_material_objects'].append(name)
  else: assert x['materials']==y['materials'],name
 assert bool(now['eye_direction']['has_forward_common_target'])==a.gaze
 results[flavor]={'sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'bytes':src.stat().st_size,'preserved_historical_scenes':len(base['scenes']),'active':'01 | B','model_scope':rows,'resources':ver['resources'],'iris_bore_geometry':now['eye_direction']}
if not a.only_geometry:
 assert compare['geometry']==compare['full']
 h1,h2=(load(Q/('hair-'+k+'.json')) for k in ('prior','delivery'));assert h1==h2
 results['legacy_hair_strands_preserved']={k:v['curves'] for k,v in h1.items()};results['release_scene_identical_both_files']=True
a.out.write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')
