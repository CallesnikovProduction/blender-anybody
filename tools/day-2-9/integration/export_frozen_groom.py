"""Extract only named native static groom curves from an authorized local frozen Blender file.
Output is private intermediate synthetic model data, not a public artifact.
No input media, references or animations read. Run inside Blender background.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import bpy,numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-sha',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--prefix',default='D29')
p.add_argument('--objects',nargs='+',choices=('Lashes','Brows','Scalp'),required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);assert not a.output.exists()
with open(bpy.data.filepath,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==a.source_sha
scene=next(s for s in bpy.data.scenes if s.name.startswith('15 |'))
data={}
for role in a.objects:
 ob=scene.objects[f'{a.prefix} | {role} • strand groom'];assert ob.type=='CURVES'
 assert not ob.modifiers and not ob.animation_data
 assert np.max(np.abs(np.asarray(ob.matrix_world)-np.eye(4)))<1e-8
 d=ob.data
 pos=np.empty(3*len(d.points),dtype=np.float32);rad=np.empty(len(d.points),dtype=np.float32)
 d.attributes['position'].data.foreach_get('vector',pos);d.attributes['radius'].data.foreach_get('value',rad)
 lens=np.array([c.points_length for c in d.curves],dtype=np.int32);assert lens.sum()==len(rad)
 data[role+'_positions']=pos.reshape(-1,3);data[role+'_radii']=rad;data[role+'_lengths']=lens
# Use file handle so caller controls the exact output filename.
with a.output.open('xb') as f:np.savez_compressed(f,**data)
print('Native frozen curve arrays extracted:',a.objects)
