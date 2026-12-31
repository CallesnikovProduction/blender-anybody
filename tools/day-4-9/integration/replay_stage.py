"""Apply named native components to the isolated, hash-pinned current scene only."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--component',action='append',default=[]);p.add_argument('--config',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath);out=a.out.resolve()
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(src)==a.expected_sha and src.resolve()!=out and not out.exists() and not a.report.exists()
ss={int(s.name[:2]):s for s in bpy.data.scenes};assert len(ss)==len(bpy.data.scenes)==36 and set(ss)==set(range(1,37));s=ss[36];cfg=json.loads(a.config.read_text());r={}
bpy.context.window.scene=s;bpy.context.window.view_layer=s.view_layers['Daylight | dressed study'];bpy.context.view_layer.update()
for i,desc in enumerate(a.component):
    path,fn=desc.rsplit(':',1);path=Path(path).resolve();sys.path.insert(0,str(path.parent));spec=importlib.util.spec_from_file_location('d49_component_'+str(i),path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);kw=cfg[fn];assert isinstance(kw,dict) and not {'prefix','scene'}.intersection(kw);q=getattr(m,fn)(s,prefix='D49',**kw)
    if isinstance(q,dict) and q.get('decision')=='HOLD':raise ValueError('component HOLD '+fn)
    r[fn]=q;bpy.context.view_layer.update()
assert set(r)==set(cfg) and len(bpy.data.scenes)==36
assert not(bpy.data.images or bpy.data.libraries or bpy.data.texts or bpy.utils.blend_paths() or any(x.library_weak_reference for x in bpy.data.user_map()))
bpy.context.window.scene=ss[1];bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True,relative_remap=True);assert sha(src)==a.expected_sha
a.report.write_text(json.dumps(r,indent=2,default=str,ensure_ascii=False)+'\n')
