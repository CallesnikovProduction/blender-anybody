"""Numerical conservative framing witness for whole-head orthographic takes.
Blender 4.3.2. Uses the immutable rig and explicitly approved source objects; no .blend writes.
"""
import argparse,sys,json,math,hashlib
from pathlib import Path
import bpy
from mathutils import Vector
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--preset',type=Path,required=True);p.add_argument('--scene-index',type=int,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--objects',nargs='+',required=True);p.add_argument('--out',type=Path,required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
assert hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest()==a.expected_sha
s=[x for x in bpy.data.scenes if x.name.startswith(f'{a.scene_index:02d} |')];assert len(s)==1;s=s[0];bpy.context.window.scene=s
deps=bpy.context.evaluated_depsgraph_get()
boxes={}
for name in a.objects:
 obj=s.objects.get(name);assert obj is not None,name
 ev=obj.evaluated_get(deps)
 if obj.type=='MESH':
  pts=np.empty((len(ev.data.vertices),3),dtype='float32');ev.data.vertices.foreach_get('co',pts.ravel())
 elif obj.type=='CURVES':
  attr=ev.data.attributes.get('position');assert attr is not None,name
  pts=np.empty((len(attr.data),3),dtype='float32');attr.data.foreach_get('vector',pts.ravel())
 else:
  pts=np.array(ev.bound_box,dtype='float32') # legacy CURVE
 assert len(pts),name
 M=np.array(ev.matrix_world,dtype='float32')
 boxes[name]=pts@M[:3,:3].T+M[:3,3]

fixture=bpy.data.scenes.new('D29 temporary framing witness')
cam=bpy.data.cameras.new('D29 temporary framing witness');co=bpy.data.objects.new(cam.name,cam);fixture.collection.objects.link(co);fixture.camera=co
bpy.context.window.scene=fixture
rig=json.loads(a.preset.read_text());report={}
for key,opt in rig['modes'].items():
 if not key.startswith('head_') or opt.get('projection','ORTHO')!='ORTHO':continue
 az,el=map(math.radians,(opt['az'],opt['el']));target=Vector([opt['x'],*opt.get('target_yz',rig['focal_target_yz'])]);offset=Vector((math.sin(az)*math.cos(el),-math.cos(az)*math.cos(el),math.sin(el)))
 cam.type='ORTHO';cam.sensor_fit='HORIZONTAL';cam.ortho_scale=opt['span'];fixture.render.resolution_x,fixture.render.resolution_y=opt['size'];fixture.render.resolution_percentage=100
 co.location=target+offset*opt.get('distance',rig['camera']['distance']);co.rotation_euler=(-offset).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update()
 row={}
 for name,points in boxes.items():
  W,H=opt['size']
  R=np.array(co.matrix_world.to_3x3(),dtype='float32')
  loc=np.array(co.location,dtype='float32')
  vals=(points-loc)@R
  px=vals[:,0]/opt['span']+0.5
  py=vals[:,1]/(opt['span']*H/W)+0.5
  minx=float(np.min(px));maxx=float(np.max(px));miny=float(np.min(py));maxy=float(np.max(py))
  row[name]={'xy_box':[[minx,miny],[maxx,maxy]],'pixel_margin_min':min(minx*W,(1-maxx)*W,miny*H,(1-maxy)*H),'is_strictly_inside':minx>0 and miny>0 and maxx<1 and maxy<1}
 report[key]=row
a.out.write_text(json.dumps({'preset_sha256':hashlib.sha256(a.preset.read_bytes()).hexdigest(),'source_sha256':a.expected_sha,'objects':report,'warning':'Hair control points and mesh vertices; curve interpolation, fibre radius and taper may exceed points. Confirm from actual render.'},indent=2,ensure_ascii=False))
