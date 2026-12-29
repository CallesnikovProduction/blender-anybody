"""Integrate the validated local crown into an editable scene without writing into history.
The input is a native copy containing exact historical scenes 01–11 and an author scene.
Run inside Blender: --python assemble_crown.py -- INPUT OUTPUT --candidate CANDIDATE_SCENE --support OBJECT [--face OBJECT].
If the author provides several scenes, list them via --drop-sandbox explicitly. Never imports/append from a second .blend.
"""
import argparse,sys
from pathlib import Path
import bpy
from mathutils import Vector
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('source',type=Path);p.add_argument('output',type=Path)
p.add_argument('--candidate',required=True);p.add_argument('--support',required=True)
p.add_argument('--face');p.add_argument('--drop-sandbox',action='append',default=[])
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);s,d=a.source.resolve(),a.output.resolve()
if s==d or d.exists():raise ValueError('Refusing to overwrite an input or existing deliverable.')
bpy.ops.wm.open_mainfile(filepath=str(s),load_ui=False,use_scripts=False)
def scene(i):
 found=[x for x in bpy.data.scenes if x.name.startswith(f'{i:02} |')];assert len(found)==1
 return found[0]
old=scene(11); active=scene(1); author=bpy.data.scenes[a.candidate]
archive=[scene(i) for i in range(1,12)]
sandbox=[bpy.data.scenes[k] for k in a.drop_sandbox]
assert len(set(sandbox))==len(sandbox) and not (set(archive)&set(sandbox))
assert set(bpy.data.scenes)==set(archive)|set(sandbox)
if author not in sandbox and author is not old:raise ValueError('Candidate source scene must be explicitly classified as a disposable author sandbox.')
for j,sc in enumerate(sandbox,1):sc.name=f'D26 integration temporary sandbox {j}'
F2_FACE='F25 | FaceFit and folded lid margins'; F2_SUPPORT='D22 | D22B_IntegratedCervicalSupport'
new=bpy.data.scenes.new('12 | Crown • Whole-head integration')
new['scope']='Editable static cranial-vault repair; not a new identity master. Eyes, gaze and neck are not upgraded.'
new['historical scenes']='Scenes 01–11 preserved; 01 remains active on reopen.'
new.unit_settings.system=old.unit_settings.system;new.unit_settings.scale_length=old.unit_settings.scale_length
pack=bpy.data.collections.new('DAY-2-6 | Editable crown and head');new.collection.children.link(pack)
items={}
def collection(parent,name):
 c=bpy.data.collections.new(name);parent.children.link(c);return c
def standalone(ob,name,coll,isolated_mesh=False):
 # Ocular copies can share exact frozen F2 mesh datablocks and shadow-ray materials without editing them.
 o=ob.copy();o.name=name
 if isolated_mesh:o.data=ob.data.copy()
 coll.objects.link(o)
 return o
c=collection(pack,'D26 | Face and accepted lids')
face=author.objects[a.face] if a.face else old.objects[F2_FACE]; assert face.type=='MESH'
items['face']=standalone(face,'D26 | FaceFit and folded lid margins',c,True)
c=collection(pack,'D26 | Cranial vault and protected neck')
support=author.objects[a.support];assert support.type=='MESH'
items['support']=standalone(support,'D26 | Cranial vault and cervical support',c,True)
for i,t in enumerate(('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle')):
 c=collection(pack,f'D26 | {t}')
 for eye in 'RL':
  key=f'Head F25 | {t} {eye}'; orig=old.objects[key]
  dup=standalone(orig,f'D26 | {t} {eye}',c)
  assert all(x.material==y.material and x.link==y.link for x,y in zip(orig.material_slots,dup.material_slots))
  items[t+' '+eye]=dup
c=collection(pack,'D26 | Ocular model datums (optional)')
for eye in 'RL':standalone(old.objects['F25 | Optical axis '+eye],'D26 | Optical axis '+eye,c)
c.hide_render=True;c.hide_viewport=True
rig=collection(new.collection,'D26 | Daylight and camera')
for o in old.objects:
 if o.type not in {'CAMERA','LIGHT'}:continue
 label=o.name.replace('D25 | ','D26 | ',1); cl=standalone(o,label,rig,True)
 if old.camera==o:
  assert cl.data.type=='ORTHO';cl.data.ortho_scale=.318;new.camera=cl
assert new.camera
new.world=old.world;new.render.engine=old.render.engine
for attr in ('device','samples','seed','use_denoising','max_bounces','transmission_bounces','transparent_max_bounces'):
 setattr(new.cycles,attr,getattr(old.cycles,attr))
for attr in ('resolution_x','resolution_y','resolution_percentage','film_transparent','use_compositing','use_sequencer'):
 setattr(new.render,attr,getattr(old.render,attr))
for attr in ('view_transform','look','exposure','gamma'):
 setattr(new.view_settings,attr,getattr(old.view_settings,attr))
new.render.filepath='//render.png'
day=new.view_layers[0];day.name='Daylight | optical, no cosmetics'
clay=new.view_layers.new('Clay | bare vault and face');clay.use=False
clay.material_override=bpy.data.materials['D25 | geometric clay']
# Do not link the old groom to new vault before its placement passes a separate explicit review.
for sc in sandbox:bpy.data.scenes.remove(sc)
assert len(bpy.data.scenes)==12
if bpy.data.images or bpy.data.libraries or bpy.data.texts or bpy.utils.blend_paths() or any(x.library_weak_reference for x in bpy.data.user_map()):
 raise RuntimeError('No media, embedded scripts, external paths or weak imported links in release.')
bpy.context.window.scene=active;bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(d), relative_remap=True,compress=True)
