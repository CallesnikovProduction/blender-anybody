"""Render fixed native portrait views without saving or editing input scene files."""
import argparse,hashlib,json,math,sys
from pathlib import Path
import bpy
from mathutils import Vector,Matrix
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene',type=int,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--takes',nargs='+',default=['front','left35','right35','clay-front','clay-left35','detail']);p.add_argument('--samples',type=int,default=48);p.add_argument('--shape',action='append',default=[],help='relative shape key name=value, render-only override');a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);source=Path(bpy.data.filepath);digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert digest(source)==a.expected_sha;a.out.mkdir(parents=True,exist_ok=False)
s=next(x for x in bpy.data.scenes if x.name.startswith(f'{a.scene:02d} |'));bpy.context.window.scene=s;bpy.context.window.view_layer=s.view_layers['Daylight | dressed study'];bpy.context.view_layer.update()
face=next(o for o in s.objects if o.name.endswith(' | FaceFit and folded lid margins'));overrides={}
for row in a.shape:
 name,value=row.rsplit('=',1);value=float(value);assert 0<=value<=1 and name in face.data.shape_keys.key_blocks;face.data.shape_keys.key_blocks[name].value=value;overrides[name]=value
bpy.context.view_layer.update()
cam=s.camera;orig_scale=cam.data.ortho_scale;matrix=cam.matrix_world.copy();target=Vector((.0002,0,-.065));assert matrix.translation.length>.2, 'Inactive scene camera matrix';base=matrix.translation-target;rot0=matrix.to_quaternion()
s.render.engine='CYCLES';s.render.resolution_percentage=100;s.render.resolution_x=512;s.render.resolution_y=640;s.render.pixel_aspect_x=s.render.pixel_aspect_y=1;s.render.use_compositing=False;s.render.use_sequencer=False;s.render.film_transparent=False;s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB';s.render.image_settings.color_depth='8';s.cycles.device='CPU';s.cycles.samples=a.samples;s.cycles.seed=23;s.cycles.use_adaptive_sampling=True;s.cycles.adaptive_threshold=.04;s.cycles.adaptive_min_samples=12;s.cycles.use_denoising=False
for take in a.takes:
 clay=take.startswith('clay-');mode=take.removeprefix('clay-');layer=s.view_layers['Clay | bare head' if clay else 'Daylight | dressed study'];bpy.context.window.view_layer=layer
 for l in s.view_layers:l.use=l==layer
 s.camera=cam;cam.matrix_world=matrix.copy();cam.data.ortho_scale=orig_scale
 if mode=='detail':
  s.camera=next(o for o in s.objects if o.type=='CAMERA' and o.name.endswith(' | Eye level'))
 elif mode=='mouth':
  t=Vector((.0015,-.045,-.044));cam.data.ortho_scale=.135;cam.location=t+Vector((0,-.55,0));cam.rotation_euler=Vector((0,1,0)).to_track_quat('-Z','Y').to_euler()
 elif mode in ('left35','right35','left65','right65','rear'):
  angle={'left35':-35,'right35':35,'left65':-65,'right65':65,'rear':180}[mode];q=Matrix.Rotation(math.radians(angle),4,'Z');cam.matrix_world=q @ matrix;cam.location=target+(q.to_3x3()@base);cam.rotation_euler=(q.to_quaternion()@rot0).to_euler()
 elif mode!='front':raise ValueError(mode)
 bpy.context.view_layer.update();s.render.filepath=str((a.out/(take+'.png')).resolve());bpy.ops.render.render(write_still=True,scene=s.name,layer=layer.name)
 c=s.camera;side={'take':take,'matrix':[list(v) for v in c.matrix_world],'camera_type':c.data.type,'lens':c.data.lens,'ortho_scale':c.data.ortho_scale,'resolution':[512,640],'samples':a.samples,'seed':23,'layer':layer.name,'engine':s.render.engine};side.update({'shape_overrides':overrides,'source_sha256':a.expected_sha,'scene':s.name,'frame':s.frame_current,'png_sha256':digest(a.out/(take+'.png')),'camera_extra':{k:getattr(c.data,k) for k in ('sensor_fit','sensor_width','sensor_height','shift_x','shift_y','clip_start','clip_end')},'lights':[{ 'role':o.name.split(' | ',1)[-1],'matrix':[list(v) for v in o.matrix_world],'type':o.data.type,'energy':o.data.energy,'color':list(o.data.color),'size':getattr(o.data,'size',None),'size_y':getattr(o.data,'size_y',None)} for o in s.objects if o.type=='LIGHT'],'world':s.world.name if s.world else None,'world_background':[(list(n.inputs['Color'].default_value),n.inputs['Strength'].default_value) for n in s.world.node_tree.nodes if n.type=='BACKGROUND'] if s.world and s.world.use_nodes else [],'view':{k:getattr(s.view_settings,k) for k in ('view_transform','look','exposure','gamma')},'cycles':{k:getattr(s.cycles,k) for k in ('use_adaptive_sampling','adaptive_threshold','adaptive_min_samples','use_denoising','max_bounces','diffuse_bounces','glossy_bounces','transmission_bounces','transparent_max_bounces')}});(a.out/(take+'.json')).write_text(json.dumps(side,sort_keys=True)+'\n')
assert digest(source)==a.expected_sha
