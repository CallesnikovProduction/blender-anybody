"""Private calibrated Blender 4.3 control generator. No save, no external/remote I/O.
blender -b --disable-autoexec INPUT.blend -t 4 --python-exit-code 1 --python control.py -- --out OUT --views all
"""
import bpy,sys,argparse,math,json
from mathutils import Vector, Matrix
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--out',required=True,type=Path);p.add_argument('--views',default='all')
p.add_argument('--body',nargs=3,default=['ChippaFaceFit','GenericCraniumClosure','GenericNeckShoulderWitness'],metavar=('FACE','CRANIUM','NECK'))
p.add_argument('--guide-collection',default='HEAD_GUIDES')
p.add_argument('--photo-cameras',type=Path); p.add_argument('--portrait-exclude',nargs='*',default=[])
p.add_argument('--size',type=int,default=512);p.add_argument('--samples',type=int,default=40)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]); a.out.mkdir(parents=True,exist_ok=True)
s=bpy.context.scene
geoms=[bpy.data.objects[n] for n in a.body];reference_layer=s.view_layers.get('Reference D') or s.view_layers[0]
# One temporary render layer keeps the source view layers, objects, geometry and shader datablocks intact on disk.
vl=s.view_layers.new('D22 CONTROL');bpy.context.window.view_layer=vl
for layer in s.view_layers:layer.use=layer==vl
def walk(node):
 yield node
 for c in node.children:yield from walk(c)
for c in walk(vl.layer_collection):c.exclude=False;c.hide_viewport=False
s.render.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=a.samples;s.cycles.seed=17;s.cycles.use_denoising=False
s.cycles.max_bounces=4;s.cycles.diffuse_bounces=2;s.cycles.glossy_bounces=2
s.render.use_compositing=False;s.render.use_sequencer=False;s.render.film_transparent=False;s.render.resolution_percentage=100
s.render.pixel_aspect_x=1;s.render.pixel_aspect_y=1;s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB'
s.render.image_settings.color_depth='8';s.render.threads_mode='FIXED';s.render.threads=min(6,bpy.context.preferences.system.threads if hasattr(bpy.context.preferences.system,'threads') and bpy.context.preferences.system.threads>0 else 4)
s.view_settings.view_transform='AgX';s.view_settings.look='None';s.view_settings.exposure=0;s.view_settings.gamma=1
s.render.use_border=False
coll=bpy.data.collections.new('D22 control transient');s.collection.children.link(coll)
def new(name,data):
 o=bpy.data.objects.new('D22 '+name,data);coll.objects.link(o);return o
cd=bpy.data.cameras.new('D22 fixed');cam=new('fixed',cd);s.camera=cam
cd.clip_start=.001;cd.clip_end=8;cd.sensor_fit='HORIZONTAL';cd.sensor_width=36;cd.dof.use_dof=False
world=bpy.data.worlds.new('D22 studio world');world.use_nodes=True;s.world=world
bg=world.node_tree.nodes.get('Background');bg.inputs[0].default_value=(.24,.24,.24,1);bg.inputs[1].default_value=.65
def mat(name,color):
 m=bpy.data.materials.new(name);m.use_nodes=True;n=m.node_tree.nodes.get('Principled BSDF');n.inputs['Base Color'].default_value=(*color,1);n.inputs['Roughness'].default_value=.77;n.inputs['Specular IOR Level'].default_value=.18;return m
clay=mat('D22 neutral clay',(.42,.42,.42));wire=mat('D22 mesh ink',(.035,.045,.055))
# Face/shapes are not modified; wire is a diagnostic material-only override over the native triangles.
wm=mat('D22 surface topology',(.42,.42,.42));tr=wm.node_tree;w=tr.nodes.new('ShaderNodeWireframe');w.use_pixel_size=True;w.inputs['Size'].default_value=.72
mix=tr.nodes.new('ShaderNodeMixRGB');mix.inputs[1].default_value=(.48,.5,.5,1);mix.inputs[2].default_value=(.025,.035,.04,1);tr.links.new(w.outputs['Fac'],mix.inputs[0]);tr.links.new(mix.outputs[0],tr.nodes.get('Principled BSDF').inputs['Base Color'])
lights=[]
for n in ('Key','Fill','Rim'):
 d=bpy.data.lights.new('D22 '+n,'AREA');o=new(n,d);lights.append(o)
og=[o for o in s.objects if o not in lights+[cam]]
oldhid={o:o.hide_render for o in og}; allcols=list(bpy.data.collections)
savedcol={c:c.hide_render for c in allcols}
orig_ref_excl={c.collection for c in walk(reference_layer.layer_collection) if c.exclude}
guidecol=bpy.data.collections.get(a.guide_collection); guideobjs=set(guidecol.all_objects) if guidecol else set()
def appears(o):
 return not oldhid[o] and not any(c in orig_ref_excl or savedcol[c] for c in o.users_collection)
# Azimuth: 0 front -Y; +90 camera +X. Roll-free, top convention image-up +Y.
TARGET=Vector((.0002,.019,-.020));scale=.275
views={'front':(0,0),'m45':(-45,0),'p45':(45,0),'m90':(-90,0),'p90':(90,0),'rear':(180,0),'top':(0,90),'low':(-20,-32),'eyes':(-12,5),'hard':(-20,-32),'portrait':(-45,0),'bare':(-45,0),'wire':(-45,0),'guides':(-45,0),'guides_front':(0,0),'guides_profile':(90,0)}
photos=json.loads(a.photo_cameras.read_text()) if a.photo_cameras else {}
wanted=a.views.split(',') if a.views!='all' else ['front','m45','p45','m90','p90','rear','top','low','eyes','hard','portrait','bare','wire']+(['guides','guides_front','guides_profile'] if guideobjs else [])+list(photos)
records={}
for name in wanted:
 photokey=name.split(':')[0];isphoto=photokey in photos
 mode=name if not isphoto else (name.split(':')[1] if ':' in name else 'bare')
 if name not in views and not isphoto:raise ValueError('Unknown view: '+name)
 # Explicitly unhide only collections necessary for each diagnostic pass.
 shown=(set(geoms) if mode not in ('portrait','guides','guides_front','guides_profile') else (guideobjs if mode.startswith('guides') else {o for o in og if appears(o) and o.type not in ['LIGHT','CAMERA'] and o.name not in a.portrait_exclude and o not in guideobjs} | set(geoms)))
 if mode.startswith('guides') and not guideobjs: raise ValueError('Missing guide collection')
 for c in allcols:
  c.hide_render=False
 for o in og:o.hide_render=o not in shown
 for o in lights:o.hide_render=False
 vl.material_override=None if mode=='portrait' or mode.startswith('guides') else (wm if mode=='wire' else clay)
 if isphoto:
  P=photos[photokey];cam.matrix_world=Matrix(P['matrix_world']);cd.type='PERSP';cd.lens=P['lens_mm'];cd.shift_x=P.get('shift_x',0);cd.shift_y=P.get('shift_y',0)
  s.render.resolution_x=P['width'];s.render.resolution_y=P['height'];target=TARGET
 else:
  az,el=map(math.radians,views[name]); off=Vector((math.sin(az)*math.cos(el),-math.cos(az)*math.cos(el),math.sin(el)))
  target=Vector((.0002,-.038,.033)) if mode=='eyes' else TARGET
  cam.location=target+off*.65
  cam.rotation_euler=((-off).to_track_quat('-Z','Y')).to_euler() if name!='top' else (0,0,0)
  cd.type='ORTHO';cd.ortho_scale=.132 if mode=='eyes' else scale;cd.shift_x=cd.shift_y=0
  s.render.resolution_x=a.size;s.render.resolution_y=round(a.size*.58) if mode=='eyes' else a.size
 bpy.context.view_layer.update();basis=cam.matrix_world.to_quaternion()
 hard=mode=='hard'
 # Coordinates mapped through camera rotation: key always screen-left; no rotating turntable light bias in A/B.
 for l,xyz,size,power in zip(lights,([(-.37,.03,.008),(.17,.13,.25),(.2,.14,-.2)] if hard else [(-.32,.19,.23),(.23,.04,.32),(.19,.28,-.18)]),([.055,.25,.13] if hard else [.24,.32,.19]),([8.0,1.1,1.25] if hard else [5.4,.95,1.8])):
  l.location=target+basis@Vector(xyz);l.rotation_euler=(target-l.location).to_track_quat('-Z','Y').to_euler();l.data.shape='DISK';l.data.size=size;l.data.energy=power
 bg.inputs[1].default_value=.22 if hard else .40
 # All numeric evidence is recorded, including transform and light positions.
 bpy.context.view_layer.update();rec={'sample_count':s.cycles.samples,'camera':list(map(list,cam.matrix_world)),'type':cd.type,'width':s.render.resolution_x,'height':s.render.resolution_y,'orthographic_scale':cd.ortho_scale if cd.type=='ORTHO' else None,'lens':cd.lens if cd.type=='PERSP' else None,'sensor_width':36,'shift':[cd.shift_x,cd.shift_y],'world_strength':bg.inputs[1].default_value,'lights':[[d.name,list(d.location),list(d.rotation_euler),d.data.energy,d.data.size] for d in lights]}
 s.render.filepath=str((a.out/(name.replace(':','-')+'.png')).resolve())
 bpy.ops.render.render(write_still=True,layer=vl.name)
 records[name]=rec
 (a.out/(name.replace(':','-')+'.camera.json')).write_text(json.dumps(rec,indent=2))
