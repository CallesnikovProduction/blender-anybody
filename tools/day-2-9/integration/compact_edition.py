"""Derive a compact edition from full release and an exact prior compact witness.
Only historical optional CURVES and now-empty collections/view layers absent in the verified
compact baseline can be removed. Scene 15 is never modified.
Run inside Blender 4.3.2 with --disable-autoexec --python-exit-code 1.
The witnesses are local model-only JSON produced by portrait_guard.py, not public reference data.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('output',type=Path);p.add_argument('--expected-sha',required=True)
p.add_argument('--prior-compact',type=Path,required=True);p.add_argument('--prior-full',type=Path,required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
src,out=a.source.resolve(),a.output.resolve()
assert src!=out and not out.exists()
with src.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==a.expected_sha
c=json.loads(a.prior_compact.read_text());f=json.loads(a.prior_full.read_text());assert len(c['scenes'])==len(f['scenes'])==14
assert set(c['scenes'])==set(f['scenes'])
bpy.ops.wm.open_mainfile(filepath=str(src),load_ui=False,use_scripts=False)
assert len(bpy.data.scenes)==15
scene15=next(s for s in bpy.data.scenes if s.name.startswith('15 |'))
remove_objects=set();remove_cols=set()
for name,base in c['scenes'].items():
 full=f['scenes'][name]
 assert set(base['objects'])<=set(full['objects'])
 for k,v in base['objects'].items():assert v==full['objects'][k]
 for ob in full['objects'].keys()-base['objects'].keys():
  assert full['objects'][ob]['type']=='CURVES'
  remove_objects.add(ob)
 sc=bpy.data.scenes[name]
 assert set(base['view_layers'])<=set(full['view_layers'])
 for vl in full['view_layers'].keys()-base['view_layers'].keys():
  assert len(sc.view_layers)>1;sc.view_layers.remove(sc.view_layers[vl])
 for k,v in base['view_layers'].items():
  old=full['view_layers'][k]
  assert v[:2]==old[:2]
  bs={x[0]:x[1] for x in v[2]};fs={x[0]:x[1] for x in old[2]}
  assert set(bs)<=set(fs) and all(bs[c]==fs[c] for c in bs)
  remove_cols|=fs.keys()-bs.keys()
for name in sorted(remove_objects):
 obj=bpy.data.objects[name];assert obj not in scene15.objects[:]
 # No mesh, no material purge, no wider unlink.
 data=obj.data;bpy.data.objects.remove(obj,do_unlink=True)
 if data.users==0:bpy.data.hair_curves.remove(data)
for name in sorted(remove_cols):
 col=bpy.data.collections[name]
 assert not col.objects and not col.children and name not in {x.name for x in scene15.collection.children_recursive}
 bpy.data.collections.remove(col,do_unlink=True)
assert not (bpy.data.images or bpy.data.libraries or bpy.data.texts or bpy.utils.blend_paths() or any(x.library_weak_reference for x in bpy.data.user_map()))
bpy.context.window.scene=next(s for s in bpy.data.scenes if s.name.startswith('01 |'))
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True,relative_remap=True)
print('Removed optional historical curves:',len(remove_objects),'and known historical groups:',len(remove_cols))
