"""Apply explicit reviewed local callables to an existing isolated Scene 15 copy.
No historical edits, no automatic replacement of accepted model. No overwrite.
"""
import argparse,hashlib,importlib.util,sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('output',type=Path);p.add_argument('--expected-sha',required=True)
p.add_argument('--component',action='append',required=True,metavar='FILE:CALLABLE')
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src,out=a.source.resolve(),a.output.resolve()
assert src!=out and not out.exists()
with src.open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==a.expected_sha.lower()
bpy.ops.wm.open_mainfile(filepath=str(src),load_ui=False,use_scripts=False)
assert len(bpy.data.scenes)==15
new=next(s for s in bpy.data.scenes if s.name.startswith('15 |'));bpy.context.window.scene=new
bpy.context.view_layer.update()
for i,desc in enumerate(a.component):
 path,fn=desc.rsplit(':',1);f=Path(path).resolve();sys.path.insert(0,str(f.parent))
 spec=importlib.util.spec_from_file_location(f'd29_aug_{i}',str(f));mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 result=getattr(mod,fn)(new,prefix='D29');print('COMPONENT APPLIED',fn,type(result).__name__)
 bpy.context.view_layer.update()
def layers(lc):
 yield lc
 for ch in lc.children:yield from layers(ch)
clay=new.view_layers['Clay | bare head']
for lc in layers(clay.layer_collection):
 if ('groom' in lc.name.lower() or 'lash' in lc.name.lower() or 'brow' in lc.name.lower()) and lc.name.startswith('D29 |'):lc.exclude=True
assert not (bpy.data.images or bpy.data.libraries or bpy.data.texts or bpy.utils.blend_paths() or any(x.library_weak_reference for x in bpy.data.user_map()))
bpy.context.window.scene=next(s for s in bpy.data.scenes if s.name.startswith('01 |'))
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True,relative_remap=True)
