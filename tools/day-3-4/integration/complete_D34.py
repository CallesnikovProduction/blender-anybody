"""Append approved appearance-only components to an exact isolated G1 Scene20.
A separate output is required; source remains fixed. No reference data."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('out',type=Path);p.add_argument('--expected-sha',required=True);p.add_argument('--component',action='append',default=[]);p.add_argument('--config',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=a.source.resolve();out=a.out.resolve()
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert src!=out and not out.exists() and not a.report.exists() and sha(src)==a.expected_sha
cfg=json.loads(a.config.read_text())
bpy.ops.wm.open_mainfile(filepath=str(src),load_ui=False,use_scripts=False)
ss={int(s.name[:2]):s for s in bpy.data.scenes}
assert len(ss)==len(bpy.data.scenes)==20 and set(ss)==set(range(1,21));new=ss[20]
assert new.name.startswith('20 |') and new.objects.get('D34 | Scalp • strand groom')
bpy.context.window.scene=new;bpy.context.window.view_layer=new.view_layers['Daylight | dressed study'];bpy.context.view_layer.update()
report={}
for i,desc in enumerate(a.component):
 path,fn=desc.rsplit(':',1);path=Path(path).resolve();assert fn in ('apply_tissue','apply_iris_pigment','apply_brow_style')
 sys.path.insert(0,str(path.parent))
 # Resolve earlier generic, repository-native component helpers without environment-dependent paths.
 for parent in path.parents:
  prior=parent/'day-3-3'
  if (prior/'groom/d33_facial_groom.py').is_file():
   sys.path[:0]=[str(prior/'groom'),str(prior/'surface')];break
 spec=importlib.util.spec_from_file_location('d34_post_component_'+str(i),path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);kw=cfg.get(fn,{});assert isinstance(kw,dict) and not {'prefix','scene'}.intersection(kw);q=getattr(m,fn)(new,prefix='D34',**kw)
 if isinstance(q,dict) and q.get('decision')=='HOLD':raise ValueError('component HOLD '+fn)
 report[fn]=q;bpy.context.view_layer.update()
assert set(cfg)<=set(report);assert len(bpy.data.scenes)==20
assert not (bpy.data.images or bpy.data.libraries or bpy.data.texts or bpy.utils.blend_paths() or any(x.library_weak_reference for x in bpy.data.user_map()))
bpy.context.window.scene=ss[1];bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True,relative_remap=True)
assert sha(src)==a.expected_sha
a.report.write_text(json.dumps(report,indent=2,default=str,ensure_ascii=False)+'\n')
