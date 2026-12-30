"""Render isolated model at explicitly provided pinhole cameras. Local registration stays private."""
import argparse,hashlib,json,sys
from pathlib import Path
import bpy
from mathutils import Matrix
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--expected-sha',required=True);p.add_argument('--scene-index',type=int,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--view',action='append',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--layer',default='Daylight | no groom');a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath);assert hashlib.sha256(src.read_bytes()).hexdigest()==a.expected_sha;cfg=json.loads(a.config.read_text());w,h=cfg['size'];a.out.mkdir(parents=True,exist_ok=False)
s=next(v for v in bpy.data.scenes if v.name.startswith(f'{a.scene_index:02d} |'));bpy.context.window.scene=s;l=s.view_layers[a.layer];bpy.context.window.view_layer=l
for v in s.view_layers:v.use=(v==l)
s.render.engine='CYCLES';s.render.resolution_x=w;s.render.resolution_y=h;s.render.resolution_percentage=100;s.render.pixel_aspect_x=s.render.pixel_aspect_y=1;s.render.use_border=False;s.render.use_crop_to_border=False;s.render.use_compositing=False;s.render.use_sequencer=False;s.render.film_transparent=False
s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB';s.render.image_settings.color_depth='8';s.cycles.samples=32;s.cycles.use_adaptive_sampling=True;s.cycles.adaptive_threshold=.035;s.cycles.adaptive_min_samples=8;s.cycles.use_denoising=False;s.cycles.seed=23
cam=s.camera;cd=cam.data;cd.type='PERSP';cd.sensor_fit='HORIZONTAL';cd.sensor_width=36.;cd.shift_x=.5/w;cd.shift_y=-.5/w;cd.clip_start=.001;cd.clip_end=3.;cd.dof.use_dof=False
for name in a.view:
 rec=cfg['views'][name];cd.lens=36*rec['f']/w;cam.matrix_world=Matrix(rec['matrix']+[[0,0,0,1]]);bpy.context.view_layer.update();s.render.filepath=str((a.out/(name+'.png')).resolve());bpy.ops.render.render(write_still=True,scene=s.name,layer=l.name)
 side={'size':[w,h],'name':name,'lens':float(cd.lens),'shift':[float(cd.shift_x),float(cd.shift_y)],'matrix':[list(row) for row in cam.matrix_world],'mode':l.name,'seed':23,'samples':32,'adaptive_threshold':.035,'source_config_sha':hashlib.sha256(a.config.read_bytes()).hexdigest()};(a.out/(name+'.camera.json')).write_text(json.dumps(side,indent=2))
(a.out/'render-input.json').write_text(json.dumps({'source_sha256':a.expected_sha,'scene':s.name,'views':a.view},indent=2));assert hashlib.sha256(src.read_bytes()).hexdigest()==a.expected_sha
