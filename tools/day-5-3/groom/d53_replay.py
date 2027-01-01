"""Replay a verified exact native distal-curve payload without regenerating
style. Reject stale source, missing physical/visibility certificates, shared
ownership or changed carrier. Only selected scalp POINT positions written."""
from __future__ import annotations
from pathlib import Path
import sys,json,hashlib,numpy as np
# This module is generic, the adjacent authored native solver contains only
# generic implementation. Owner supplies private payload paths and SHA256.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from d53_distal_curls import native,sha,digest,choose,role_data,carriers
from d39_brow_infill import _read

def native_manifest(scene,prefix):
    choose(scene);rows={}
    for layer in ('Scalp','Brows','Lashes'):
        o=scene.objects[prefix+' | '+layer+' • strand groom'];P,R,N,A=_read(o);d=o.data
        assert len(o.users_scene)==1 and d.users==1 and not o.modifiers and o.parent is None and d.surface is None
        rows[layer]={'count':int(len(P)),'shape':list(P.shape),'position_sha':sha(P),'radius_sha':sha(R),'count_sha':sha(N),'attribute_sha':{k:sha(v)for k,v in sorted(A.items())},'matrix':[[float(x)for x in r]for r in o.matrix_world],'slots':[[x.link,x.material.name if x.material else None]for x in o.material_slots],'surface_none':True,'modifiers_empty':True}
    gs=role_data(scene,prefix);return {'roles':rows,'carriers':{k:{'position':sha(v),'ordered_triangles':sha(t)}for k,(v,t)in gs.items()}}
def apply_verified_c1(scene,prefix,config):
    c=json.loads(Path(config).read_text())if isinstance(config,(str,Path))else dict(config);assert c['component']=='D53 distal curls verified payload'
    def load(k):
        p=Path(c[k+'_path']);assert digest(p)==c[k+'_sha'],('stale/inexact private artifact',k);return p
    manifest=json.loads(load('parent_manifest').read_text());rep=json.loads(load('report').read_text());z=np.load(load('arrays'),allow_pickle=False);g=np.load(load('groups'),allow_pickle=False)
    assert native_manifest(scene,prefix)==manifest, 'Changed parent native roles/carrier, new proof required'
    assert rep['decision']=='PASS'and rep['visible_gate_pass'] and rep['source_position_sha']==manifest['roles']['Scalp']['position_sha']and rep['radius_sha']==manifest['roles']['Scalp']['radius_sha']
    assert len(rep['states'])==30 and all(not any(x['scalp'][k]for k in ('bad_roots','lost_exit','axis','capsule'))for x in rep['states'])
    assert len(rep['opacity'])==10 and all(x['pass']for x in rep['opacity'])and len(rep['brow_coverage'])==5 and not any(x['new_covered']for x in rep['brow_coverage'])
    assert len(rep['rear'])==2 and all(x['pass']for x in rep['rear'])and not any(rep['physical'][k]for k in ('bad_roots','lost_exit','axis','capsule'))
    o,P,R,N,A=native(scene,prefix);Q=z['P'];assert Q.dtype==P.dtype and Q.shape==P.shape and sha(Q)==rep['position_sha']and np.array_equal(z['R'],R)and np.array_equal(z['labels'],g['labels'])and np.array_equal(z['pivot'],g['pivot'])
    ch=np.any(Q!=P,axis=(1,2));assert int(ch.sum())==rep['changed'] and np.array_equal(Q[g['rear']],P[g['rear']]) and np.array_equal(Q[:,:3],P[:,:3])
    for i in np.flatnonzero(ch):assert np.array_equal(Q[i,:z['pivot'][i]+1],P[i,:z['pivot'][i]+1])
    er=float(np.max(abs(np.linalg.norm(np.diff(Q.astype(float),axis=1),axis=2).sum(1)-np.linalg.norm(np.diff(P.astype(float),axis=1),axis=2).sum(1)))*1000);assert er<.001
    o.data.attributes['position'].data.foreach_set('vector',Q.reshape(-1,3).ravel());o.data.update_tag();q,r,n,a=_read(o);assert np.array_equal(q,Q)and np.array_equal(r,R)and np.array_equal(n,N)and all(np.array_equal(a[k],A[k])for k in A if k!='position')
    actual=native_manifest(scene,prefix);expected=json.loads(json.dumps(manifest));expected['roles']['Scalp']['position_sha']=sha(Q);expected['roles']['Scalp']['attribute_sha']['position']=sha(a['position']);assert actual==expected
    return {'decision':'PASS','method':'Exact certified native payload replay; source/current parent all native roles, attributes, material slots, matrix and active carrier arrays exact. No style solve or repeat heavy physical, certificate bytes SHA pinned. Reopen candidate and separately verify native payload. No visual promotion on replay alone.','position_sha':sha(q),'radius_sha':sha(r),'changed':int(ch.sum()),'arc_error_mm':er,'parent_manifest_sha':c['parent_manifest_sha'],'report_sha':c['report_sha'],'payload_sha':c['arrays_sha']}
