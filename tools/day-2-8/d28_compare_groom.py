"""Compare emitted D28 summaries, not assets or private coordinates."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('baseline',type=Path);p.add_argument('candidate',type=Path)
a=p.parse_args()
b=json.loads((a.baseline/'summary.json').read_text());c=json.loads((a.candidate/'summary.json').read_text())
o={'input_sha':[b['source_sha256'],c['source_sha256']],'same_evaluated_component_digest':{k:x==c['mesh_digests'].get(k) for k,x in b['mesh_digests'].items()},'rim':{},'direct_probe_by_view_eye':{},'legacy_contact':{},'geometry_interface':{}}
for s,x in b['folded_aperture'].items():
 y=c['folded_aperture'].get(s);o['rim'][s]=None if y is None else {
  'vertex_count':[x['native_rim_vertex_count'],y['native_rim_vertex_count']],
  'same_rim_id_digest':x['rim_vertex_id_digest']==y['rim_vertex_id_digest'],
  'same_rim_positions_digest':x['rim_positions_digest']==y['rim_positions_digest'],
  'sclera_nearest_p50_mm':[x['sclera_nearest_mm']['p50'],y['sclera_nearest_mm']['p50']],
  'cornea_nearest_p50_mm':[x['cornea_nearest_mm']['p50'],y['cornea_nearest_mm']['p50']]}
for v,bb in b['pupil_geometry'].items():
 if v not in c['pupil_geometry']:continue
 cc=c['pupil_geometry'][v];o['direct_probe_by_view_eye'][v]={}
 for s,x in bb.items():
  y=cc[s]
  o['direct_probe_by_view_eye'][v][s]={
   'ratio':[x['central_bore_visible_ratio'],y['central_bore_visible_ratio']],
   'first_opaque_central_bore':[x['central_bore_iris_cleared_q'],y['central_bore_iris_cleared_q']],
   'ahead_bore_opaque_legacy':[x['legacy_in_front_of_first_opaque'],y['legacy_in_front_of_first_opaque']],
   'aperture_legacy_interception':[
    x.get('projected_fold_boundary_samples',{}).get('legacy_intervenes'),
    y.get('projected_fold_boundary_samples',{}).get('legacy_intervenes')]}
for n,x in b['contact'].items():
 y=c['contact'][n]
 rec={'same_original_groom_digest':x['digest']==y['digest'],'roots_or_verts_front':[x['in_front_by_002mm'],y['in_front_by_002mm']],
    'first_owner_changed_aggregate':x['first_hit_owners']!=y['first_hit_owners'],'max_near_skin_mm':[x['nearest_skin_mm']['max'],y['nearest_skin_mm']['max']]}
 rec['new_intersections']={k:(q['pairs']-x['triangle_overlap'].get(k,{'pairs':0})['pairs'])for k,q in y.get('triangle_overlap',{}).items() if q['pairs']>x['triangle_overlap'].get(k,{'pairs':0})['pairs']}
 o['legacy_contact'][n]=rec
for s,x in b.get('original_geometry_interface',{}).items():
 y=c.get('original_geometry_interface',{}).get(s,{})
 o['geometry_interface'][s]={k:[v['triangle_pairs'],y.get(k,{}).get('triangle_pairs')]for k,v in x.items()}
(a.candidate/'compare-to-D27.json').write_text(json.dumps(o,ensure_ascii=False,indent=2))
