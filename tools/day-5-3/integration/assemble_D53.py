"""Clone the verified unified engineering substrate into isolated Scene39. No source media."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('out',type=Path);p.add_argument('--expected-sha',required=True);p.add_argument('--base-scene',type=int,choices=(36,),default=36);p.add_argument('--component',action='append',default=[]);p.add_argument('--config',type=Path);p.add_argument('--report',type=Path);p.add_argument('--selection',choices=('groom','material','groom-material','groom-study','hold'));a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=a.source.resolve();out=a.out.resolve()
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert src!=out and not out.exists() and sha(src)==a.expected_sha;cfg=json.loads(a.config.read_text()) if a.config else {};assert not a.report or not a.report.exists()
bpy.ops.wm.open_mainfile(filepath=str(src),load_ui=False,use_scripts=False)
ss={int(s.name[:2]):s for s in bpy.data.scenes};assert len(ss)==len(bpy.data.scenes)==38 and set(ss)==set(range(1,39));old=ss[a.base_scene];new=bpy.data.scenes.new('39 | Whole portrait • Reference-first reconstruction');new.unit_settings.system=old.unit_settings.system;new.unit_settings.scale_length=old.unit_settings.scale_length
new['scope']='Editable whole-portrait reconstruction study. No likeness acceptance claimed.';new['archive']='Historical scenes 01–38 remain intact; B stays the open-time scene.';new['source_media']='No reference images, video or registration embedded.';new['scope_history']='Starts from verified S36, with all earlier studies preserved.'+' Scene35 remains working until independent acceptance; all prior scenes preserved.'
def rename(n):
 if n.startswith(('D49 | ',)):return 'D53 | '+n.split(' | ',1)[1]
 if n.startswith(('DAY-4-9 |',)):return 'DAY-5-3 | Whole portrait'
 raise ValueError(n)
obs={};cols={}
def dup(c,parent):
 k=bpy.data.collections.new(rename(c.name));cols[c]=k;parent.children.link(k)
 for prop in ('hide_render','hide_viewport','hide_select'):setattr(k,prop,getattr(c,prop))
 for ob in c.objects:
  assert ob not in obs;x=ob.copy();x.name=rename(ob.name)
  if ob.data:x.data=ob.data.copy()
  k.objects.link(x);obs[ob]=x
 for ch in c.children:dup(ch,k)
# S19 already excludes earlier optical experiments.
for c in old.collection.children:dup(c,new.collection)
assert len(obs)==len(old.objects) and not old.collection.objects
for ob,x in obs.items():
 if ob.parent:x.parent=obs[ob.parent];x.matrix_parent_inverse=ob.matrix_parent_inverse.copy()
 for blocks in (x.modifiers,x.constraints):
  for m in blocks:
   for prop in m.bl_rna.properties:
    if prop.type=='POINTER' and not prop.is_readonly:
     v=getattr(m,prop.identifier,None)
     if isinstance(v,bpy.types.Object):assert v in obs;setattr(m,prop.identifier,obs[v])
new.camera=obs[old.camera];new.world=old.world.copy();new.world.name='D53 | Neutral daylight world'
for k in ('engine','resolution_x','resolution_y','resolution_percentage','pixel_aspect_x','pixel_aspect_y','use_compositing','use_sequencer','film_transparent'):setattr(new.render,k,getattr(old.render,k))
new.render.filepath='//render.png'
for k in ('device','samples','seed','use_denoising','use_adaptive_sampling','adaptive_threshold','adaptive_min_samples','max_bounces','diffuse_bounces','glossy_bounces','transmission_bounces','transparent_max_bounces'):setattr(new.cycles,k,getattr(old.cycles,k))
for k in ('view_transform','look','exposure','gamma'):setattr(new.view_settings,k,getattr(old.view_settings,k))
def layers(x):
 yield x
 for c in x.children:yield from layers(c)
for i,l in enumerate(old.view_layers):
 v=new.view_layers[0] if i==0 else new.view_layers.new(l.name);v.name=l.name;v.use=l.use;v.material_override=l.material_override;d={x.collection:x for x in layers(v.layer_collection)}
 for x in layers(l.layer_collection):
  if x.collection==old.collection or x.collection not in cols:continue
  y=d[cols[x.collection]]
  for key in ('exclude','holdout','indirect_only','hide_viewport'):setattr(y,key,getattr(x,key))
bpy.context.window.scene=new;bpy.context.window.view_layer=new.view_layers['Daylight | dressed study'];
bpy.context.view_layer.update();report={}
for i,desc in enumerate(a.component):
 path,fn=desc.rsplit(':',1);path=Path(path).resolve();sys.path.insert(0,str(path.parent));spec=importlib.util.spec_from_file_location('d43_component_'+str(i),path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);kw=cfg.get(fn,{});assert isinstance(kw,dict) and not {'prefix','scene'}.intersection(kw);q=getattr(m,fn)(new,prefix='D53',**kw)
 if isinstance(q,dict) and q.get('decision')=='HOLD':raise ValueError('component HOLD '+fn)
 report[fn]=q;bpy.context.view_layer.update()
assert set(cfg)<=set(report);assert len(bpy.data.scenes)==39
if a.selection:
    selected = a.selection in ('groom','material','groom-material')
    material = bpy.data.materials.get('D53 | Layered dry and moist vermilion')
    if material is not None:
        material.node_tree.nodes['D53 | Vermilion epithelium / 0 = inherited optics'].outputs[0].default_value = 1.0 if a.selection in ('material','groom-material') else 0.0
    new['scope']='Static editable reference-first reconstruction. Selection: '+a.selection+'. No exact appearance or animation claim.'
    new['selected_working_scene']=new.name if selected else ss[35].name
    new['selected_engineering_scene']=ss[36].name
    new['static_contract']='Static native study, not animation, identity validation, or calibrated anatomy.'

assert not (bpy.data.images or bpy.data.libraries or bpy.data.texts or bpy.utils.blend_paths() or any(x.library_weak_reference for x in bpy.data.user_map()))
bpy.context.window.scene=ss[1];bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True,relative_remap=True);assert sha(src)==a.expected_sha
if a.report:a.report.write_text(json.dumps(report,indent=2,default=str,ensure_ascii=False)+'\n')
