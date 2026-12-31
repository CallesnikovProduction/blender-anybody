"""Hash-pinned COW replay of selected native strand geometry and optional pigment.
Deliberately rejects changed actual ordered carrier triangles or coordinates.
If anatomy moves them, a separately verified frame transfer is required.
"""
from pathlib import Path
import json,numpy as np,sys
from d49_flow_hair import native,sha,digest,cfg,choose,apply_flow_material
from d32_aperture_groom_probe import mesh
from d34_layered_hair import FACE
def apply_h2_replay(scene,prefix,config):
    c=cfg(config);p=Path(c['payload']);m=Path(c['manifest']);s=Path(c['style_config']);assert digest(p)==c['payload_sha']and digest(m)==c['manifest_sha']and digest(s)==c['style_config_sha']
    a=json.loads(m.read_text());z=np.load(p,allow_pickle=False);assert a['payload_sha']==c['payload_sha']and a['config_sha']==c['style_config_sha']
    o,P,R,N,A=native(scene,prefix);d=o.data
    assert a['old']=={'position':sha(P),'radius':sha(R),'lengths':sha(N),'attrs':{k:sha(x)for k,x in A.items()},'material':o.material_slots[0].material.name}
    assert not np.any(A['d33_attach_owner'])
    V,T=mesh(scene.objects[prefix+' | '+FACE]);ids=np.unique(A['d33_attach_triangle'][:,0])
    assert np.array_equal(ids,z['host_ids'])and np.array_equal(T[ids],z['host_rows'])and np.array_equal(V[T[ids]],z['host_coords']),'Actual groom host geometry changed: HOLD'
    Q=z['positions'];t=z['tone'];assert Q.dtype==P.dtype and Q.shape==P.shape and np.array_equal(Q[:,:3],P[:,:3])and sha(Q)==a['new_position_sha']and sha(t)==a['tone_sha']
    assert np.array_equal(R,z['radii'])and np.array_equal(N,z['lengths'])and sha(R)==a['new_radius_sha']
    d.attributes['position'].data.foreach_set('vector',Q.reshape(-1,3).ravel());d.update_tag()
    # native returns object, positions, radii, lengths, attrs.
    j,q,r,n,b=native(scene,prefix);assert np.array_equal(q,Q)and np.array_equal(r,R)and np.array_equal(n,N)and all(np.array_equal(b[k],A[k])for k in A if k!='position')
    style=apply_flow_material(scene,prefix,cfg(s),t)if c.get('apply_material',False)else None
    return {'decision':'PASS','positions_sha256':sha(Q),'radii_sha256':sha(R),'tone_sha256':sha(t)if style else None,'material':o.material_slots[0].material.name,'actual_host_rows_coords_exact':True,'roots_first3_exact':True,'optional_material':style,'limits':'Exact native payload custody; actual integrated old-pose/physical/opaque checks still required.'}
