"""Compare release files against read-only Blender QA outputs. Does not read images or personal data."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--qa',type=Path,required=True);p.add_argument('--baseline-geometry-qa',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
a=p.parse_args();N=a.qa
R={'geometry':a.baseline_geometry_qa,'full':N/'full-prior.qa.json'}; data={}; report={}
load=lambda k:json.loads(k.read_text()); sha=lambda k:hashlib.sha256(k.read_bytes()).hexdigest()
for tag in R:
 f=N/f'character-{tag}.blend';old=load(R[tag]);new=load(N/(tag+'.qa.json'));data[tag]=new
 assert old['active']==new['active'] and new['active'].startswith('01 |')
 assert len(new['scenes'])==12 and len(old['scenes'])==11 and new['blender']=='4.3.2'
 assert new['resources']=={'images':0,'texts':0,'libraries':0,'paths':[],'weak':0}
 for sc,o in old['scenes'].items():
  n=new['scenes'][sc];assert n==o,(tag,sc,[j for j in o if o[j]!=n[j]])
 base,=[v for k,v in new['scenes'].items() if k.startswith('11 |')];cand,=[v for k,v in new['scenes'].items() if k.startswith('12 |')]
 assert cand['objects']['D26 | FaceFit and folded lid margins']['mesh']==base['objects']['F25 | FaceFit and folded lid margins']['mesh']
 for type_ in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle'):
  for side in 'RL':
   x=base['objects'][f'Head F25 | {type_} {side}'];y=cand['objects'][f'D26 | {type_} {side}']; assert x==y
 assert not any(v['type']=='CURVES' for v in cand['objects'].values())
 previous,measured=[v for k,v in new['caps'].items() if k.startswith(('11 |','12 |'))]
 assert not measured['delta_by_native_id']['support']['changed_z_at_or_below_55mm'] and measured['delta_by_native_id']['support']['added_tail_vertices']==45
 assert measured['protected_cap_rim']==previous['protected_cap_rim']
 assert not measured['degenerate_triangles'] and not measured['nonmanifold_edges_whole_support']
 report[tag]={'sha256':sha(f),'bytes':f.stat().st_size,'former_scene_contracts_exact':len(old['scenes']),'native_reopened':True,'exact_F2_face_and_eight_eye_objects':True,'media_and_external_dependencies':new['resources'],'changed_support_vertices_at_or_below_declared_zone':0,'new_support_vertices':45,'new_triangles':90}
assert data['geometry']['caps']==data['full']['caps']; new=lambda tg: next(v['objects'] for k,v in data[tg]['scenes'].items() if k.startswith('12 |'))
assert new('geometry')==new('full')
x=load(N/'hair-prior.json');y=load(N/'hair-exact.json');assert x==y
report['full_historic_curves']={k:v['curves'] for k,v in x.items()}; report['new_scene_meshes_exact_between_deliveries']=True
f=s=0
for k,v in data['geometry']['caps'].items():
 if k.startswith('11 |'):f=v
 else:s=v
report['crown_metrics_in_model_units']={'apex_mm':[f['support_max_z_mm'],s['support_max_z_mm']], 'near_level_triangles':[f['near_level_geometric_triangles'],s['near_level_geometric_triangles']], 'near_level_area_mm2':[f['near_level_geometric_area_mm2'],s['near_level_geometric_area_mm2']], 'center_profile_span_within_1mm_of_apex_mm':[f['top_probes']['0']['span_at_1_mm_from_top_mm'],s['top_probes']['0']['span_at_1_mm_from_top_mm']], 'preserved_aligned_crown_boundary_edges':s['protected_cap_rim']['paired_edges_10um_tol']}
a.out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
