"""Freeze and replay native strand geometry by exact hashes on identical carriers."""
import bpy,numpy as np,hashlib,sys
from pathlib import Path
from d46_rail_groom import _read,shader,cfg,choose,HAIR

def sig(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def freeze(scene,prefix,output):
 o=scene.objects[prefix+' | '+HAIR];P,R,N,A=_read(o);assert not Path(output).exists();np.savez_compressed(output,positions=P.astype('<f4'),radii=R.astype('<f4'),lengths=N.astype('<i4'),tone=A['d46_ribbon_tone'].astype('<f4'));print('FROZEN',sig(P),sig(R),sig(A['d46_ribbon_tone']))
def replay_rail(scene,prefix,config):
 c=dict(config);choose(scene);o=scene.objects[prefix+' | '+HAIR];d=o.data;assert d.users==1 and len(o.users_scene)==1 and o.parent is None and d.surface is None and not o.modifiers
 p=Path(c['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==c['payload_sha'];z=np.load(p,allow_pickle=False)
 P,R,N,A=_read(o);Q=z['positions'];tone=z['tone'].reshape(-1);assert sig(P)==c['old_position_sha'] and sig(Q)==c['new_position_sha'] and sig(R)==c['radius_sha'] and np.array_equal(R,z['radii']) and np.array_equal(N,z['lengths']) and Q.shape==P.shape and Q.dtype==P.dtype and np.array_equal(Q[:,:3],P[:,:3])
 old=o.material_slots[0].material;d.attributes['position'].data.foreach_set('vector',Q.reshape(-1,3).ravel());d.update_tag()
 if c['apply_material']:
  assert sig(tone)==c['tone_sha'];shader(o,tone,prefix,cfg(c['style']))
 else:assert o.material_slots[0].material==old
 q,r,n,a=_read(o);assert np.array_equal(q,Q) and np.array_equal(r,R) and np.array_equal(n,N) and all(np.array_equal(a[k],A[k])for k in A if k!='position')
 return {'decision':'PASS','replay_position_sha':sig(q),'material':o.material_slots[0].material.name,'native_roots_exact':True,'geometry_only':not c['apply_material']}
