"""Replay certified native independent brow companion tier on isolated scene.
Private exact source/target payload and certificate; no source imagery. If
carrier differs, new actual physical + opacity/state checks are mandatory.
"""
from pathlib import Path
import hashlib,json,numpy as np
from d54_brow_tier import get,array_sig,_read,choose,carriers,add_verified,check_actual,config

def file_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def apply_verified_b3(scene,prefix,config_data):
    c=config(config_data);choose(scene)
    cert=Path(c['certificate']);payload=Path(c['payload'])
    assert file_sha(cert)==c['certificate_sha'] and file_sha(payload)==c['payload_sha']
    r=json.loads(cert.read_text());assert r['decision']=='PASS' and len(r['states'])==30 and len(r['opacity'])==10 and all(x['pass']for x in r['visible'])
    assert not any(x[k]for x in r['opacity']for k in ('added_ap','added_ip','pupil'))
    assert not any(x[k]for x in [r['physical']]+[s['new_tier']for s in r['states']]for k in ('lost_exit','axis','capsule'))
    assert all(s['native_hosts_exact'] for s in r['states'])
    o=get(scene,prefix,'Brows');P,R,N,A=_read(o);assert array_sig(A)==r['source_brow_attrs']
    assert array_sig(_read(get(scene,prefix,'Scalp'))[3])==r['source_scalp_attrs'] and array_sig(_read(get(scene,prefix,'Lashes'))[3])==r['source_lash_attrs']
    a=np.load(payload,allow_pickle=False);Q,W=a['P'],a['R'];M={k:a[k]for k in A if k not in ('position','radius')}
    assert len(Q)==r['new_curves']and Q.shape[1:]==P.shape[1:]and W.shape[1:]==R.shape[1:]
    proposed={k:np.concatenate((v,Q.reshape(-1,3)if k=='position'else W.reshape(-1,1)if k=='radius'else M[k]),axis=0)for k,v in A.items()}
    assert array_sig(proposed)==r['target_brow_attrs']
    F,S,E,X=carriers(scene,prefix)
    # Names may change by scene prefix; compare exact role-identified arrays,
    # not just object names. Current source owner/mat remains checked above.
    canon=lambda z:{k.split(' | ',1)[-1]:v for k,v in z.items()}
    exact=canon(X.marks)==canon(r['carrier_hashes'])
    derivative=None
    if not exact:
        derivative=check_actual(scene,prefix,Q,W,M,c)
        if derivative['decision']!='PASS':return {'decision':'HOLD','dependency':derivative}
    # Root attachment and all state proofs are bound to exact native face/
    # eye geometry; a caller changing prior key blocks must cold validate.
    actual=add_verified(o,P,R,N,A,Q,W,M)
    assert actual==r['target_brow_attrs']
    return {'decision':'PASS','target_brow_attrs':actual,'old_prefix_exact':True,'inherited_scalp_and_lashes_exact':True,'selected_carrier_exact':exact,'dependency':derivative,'new_curves':len(Q),'certificate_sha':c['certificate_sha'],'payload_sha':c['payload_sha']}
