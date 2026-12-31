"""Replay a verified static groom position payload on an identical carrier.
Only numeric coordinates from an authorized native candidate, never references.
"""
import argparse,sys,hashlib
from pathlib import Path
import numpy as np,bpy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--action',choices=('freeze','apply'),required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--payload',type=Path,required=True);p.add_argument('--old-position-sha',required=True);p.add_argument('--new-position-sha',required=True);p.add_argument('--radius-sha',required=True);p.add_argument('--out',type=Path)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath)
def fs(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ns(x):return hashlib.sha256(x.tobytes()).hexdigest()
assert fs(src)==a.expected_sha
s=next(x for x in bpy.data.scenes if x.name.startswith('32 |'));o=s.objects['D45 | Scalp • strand groom'];d=o.data
def read():
 P=np.empty(len(d.points)*3,dtype='<f4');d.attributes['position'].data.foreach_get('vector',P)
 R=np.empty(len(d.points),dtype='<f4');d.attributes['radius'].data.foreach_get('value',R)
 return P,R
P,R=read();assert ns(R)==a.radius_sha
if a.action=='freeze':
 assert ns(P)==a.new_position_sha and not a.payload.exists()
 np.save(a.payload,P,allow_pickle=False)
else:
 assert ns(P)==a.old_position_sha and a.out and not a.out.exists()
 Q=np.load(a.payload,allow_pickle=False);assert Q.shape==P.shape and Q.dtype==P.dtype and ns(Q)==a.new_position_sha and len(d.curves)==18500
 # Preserve all root and first exits by checking actual native curve offsets.
 for c in d.curves:
  i=c.first_point_index*3
  assert np.array_equal(P[i:i+9],Q[i:i+9])
 d.attributes['position'].data.foreach_set('vector',Q);d.update_tag();new,rad=read()
 assert np.array_equal(new,Q) and np.array_equal(rad,R)
 bpy.context.window.scene=next(x for x in bpy.data.scenes if x.name.startswith('01 |'));bpy.context.preferences.filepaths.save_version=0
 bpy.ops.wm.save_as_mainfile(filepath=str(a.out.resolve()),compress=True,relative_remap=True)
 assert fs(src)==a.expected_sha
