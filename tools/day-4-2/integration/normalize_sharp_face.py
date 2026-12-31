"""Normalize explicit all-smooth FACE boolean storage in the isolated S29 only."""
import argparse,hashlib,sys
from pathlib import Path
import numpy as np,bpy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
src=Path(bpy.data.filepath);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(src)==a.expected_sha and not a.out.exists()
s=next(x for x in bpy.data.scenes if x.name.startswith('29 |'))
for suffix in ('FaceFit and folded lid margins','Cranial vault and cervical support'):
    o=s.objects['D42 | '+suffix];m=o.data;assert set(o.users_scene)=={s} and m.users==1
    def payload():
        return ([tuple(v.co) for v in m.vertices],[tuple(e.vertices) for e in m.edges],[(l.vertex_index,l.edge_index) for l in m.loops],[(tuple(f.vertices),f.use_smooth) for f in m.polygons],[tuple(n.vector) for n in m.corner_normals])
    old=payload();assert all(x.use_smooth for x in m.polygons)
    attr=m.attributes.get('sharp_face')
    if attr is None:attr=m.attributes.new('sharp_face','BOOLEAN','FACE')
    assert attr.domain=='FACE' and attr.data_type=='BOOLEAN' and len(attr.data)==len(m.polygons)
    assert not any(x.value for x in attr.data)
    m.update(calc_edges=False)
    assert payload()==old
bpy.context.window.scene=next(x for x in bpy.data.scenes if x.name.startswith('01 |'))
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(a.out),compress=True,relative_remap=True)
assert sha(src)==a.expected_sha
