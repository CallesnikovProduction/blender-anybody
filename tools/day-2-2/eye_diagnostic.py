"""Diagnostic D22-S0. Blender 4.3.2: blender -b --disable-autoexec -t 2 D2B.blend --python macro.py -- /path/to/evidence
No save_as_mainfile, no data export; only PNGs and a JSON manifest in the explicit output directory."""
import sys, os, bpy, json, hashlib, math
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np
from collections import Counter
if '--' not in sys.argv or len(sys.argv[sys.argv.index('--')+1:]) != 1:raise SystemExit('Pass output directory after --')
out=Path(sys.argv[-1]).resolve();out.mkdir(parents=True,exist_ok=True)
baseline_sha='8f57c14f8b203b8ddf5e585424d99c308d505f7049b0664c3939be6ee5e08253'
assert hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest()==baseline_sha
s=bpy.context.scene
face=bpy.data.objects['ChippaFaceFit']
def evaluated_arrays(o):
 obj=o.evaluated_get(bpy.context.evaluated_depsgraph_get()); mesh=obj.to_mesh()
 a=np.array([list(obj.matrix_world@v.co) for v in mesh.vertices])
 fs=[list(p.vertices) for p in mesh.polygons]; obj.to_mesh_clear()
 return a,fs
a,fs=evaluated_arrays(face); face_tree=BVHTree.FromPolygons(a.tolist(),fs)
def incidence(fs):
 return Counter(tuple(sorted((va,vb))) for f in fs for va,vb in zip(f,f[1:]+f[:1]))
def boundary_edges(fs): return [e for e,d in incidence(fs).items() if d==1]
fedges=np.array(boundary_edges(fs));start=a[fedges[:,0]];vec=a[fedges[:,1]]-start
def closest_rim_to_face(p):
 t=np.clip(np.sum((p-start)*vec,axis=1)/np.maximum(np.einsum('ij,ij->i',vec,vec),1.e-24),0,1)
 return np.min(np.linalg.norm(start+t[:,None]*vec-p,axis=1))*1000
def stats(v):return {k:round(float(u),4) for k,u in zip(('min','p50','p95','max'),np.percentile(v,[0,50,95,100]))}
eyes={}
for o in bpy.data.objects:
 if not o.name.startswith('Eye aperture and iris'):continue
 xyz,polys=evaluated_arrays(o); cent=xyz[0];bd_idx=np.unique(np.array(boundary_edges(polys)));bd=xyz[bd_idx]
 mid=bd.mean(0);normal=np.linalg.svd(bd-mid,full_matrices=False)[2][-1]
 if normal[1]>0:normal=-normal
 signed=(xyz-mid)@normal
 aperture_distances=[closest_rim_to_face(p) for p in bd]
 mat=o.material_slots[0].material; node=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED');attr=o.data.color_attributes['Color']
 colors=np.array([d.color[:] for d in attr.data])[:,:3]
 hit=face_tree.ray_cast(Vector((cent[0],-.3,cent[2])),Vector((0,1,0)),.45)[0]
 eyes[o.name]=dict(vertices=len(xyz),faces=len(polys),edges=len(incidence(polys)),incidence=dict(Counter(incidence(polys).values())),
   patch_radial_vertex0_world_mm=(cent*1000).tolist(),origin_world=list(o.matrix_world.translation),bbox_world_mm=np.ptp(xyz,axis=0).tolist(),
   rim_verts=len(bd),rim_best_fit_normal_to_camera=normal.tolist(),vertex0_ahead_rim_best_fit_plane_mm=round(float(signed[0]*1000),4),
   max_projection_ahead_plane_mm=round(float(max(signed)*1000),4),
   rim_plane_residual_abs_mm=stats(np.abs((bd-mid)@normal)*1000),nearest_face_open_edge_mm=stats(aperture_distances),
   behind_aperture_on_centerline_facefit_y_mm=float(1000*hit[1]) if hit else None,
   material=mat.name,bsdf_roughness=node.inputs['Roughness'].default_value,transmission=node.inputs['Transmission Weight'].default_value,ior=node.inputs['IOR'].default_value,
   color_source='POINT/BYTE_COLOR, linear values read after sRGB decoding',color_components_min=colors.min(0).tolist(),color_components_max=colors.max(0).tolist(),
   unique_colours=len(np.unique(colors,axis=0)),material_uses_external_images=False,modifiers=[m.name for m in o.modifiers])
 eyes[o.name]['bbox_world_mm']=(1000*np.ptp(xyz,axis=0)).tolist()
left=bpy.data.objects['Eye aperture and iris • approximate L']
center=Vector((.0317,-.0370,.0296));cam=bpy.data.objects.new('D22S0 temporary diagnostic',bpy.data.cameras.new('D22S0 temporary diagnostic'))
s.collection.objects.link(cam);cam.location=center+Vector((0,-.28,0));cam.rotation_euler=(center-cam.location).to_track_quat('-Z','Y').to_euler()
cam.data.type='ORTHO';cam.data.ortho_scale=.045;cam.data.clip_start=.001;cam.data.clip_end=2;cam.data.dof.use_dof=False;s.camera=cam
s.render.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=28;s.cycles.use_denoising=False;s.cycles.seed=11
s.render.resolution_x=660;s.render.resolution_y=480;s.render.resolution_percentage=100;s.render.pixel_aspect_x=1;s.render.pixel_aspect_y=1;s.render.use_border=False
s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB';s.render.film_transparent=False;s.use_nodes=False;s.render.use_sequencer=False
def dump_light(o):return dict(matrix_world=[list(row) for row in o.matrix_world],power=o.data.energy,shape=o.data.shape,size=o.data.size)
lights=[o for o in s.objects if o.type=='LIGHT']
def render(name):s.render.filepath=str(out/(name+'.png'));bpy.ops.render.render(write_still=True)
baseline_lights={o.name:dump_light(o) for o in lights}
manifest=dict(input=baseline_sha,base=bpy.app.version_string,eyes=eyes,geometry_units='m in scene, mm for reported coordinates',reference_photos=False,camera_center_world_m=list(center),ortho_width_m=cam.data.ortho_scale,resolution_px=[660,480],view_settings=dict(transform=s.view_settings.view_transform,look=s.view_settings.look,exposure=s.view_settings.exposure,gamma=s.view_settings.gamma),cycles_samples=s.cycles.samples,original_lights=baseline_lights)
render('01-original-soft')
for o in lights:o.hide_render=True
data=bpy.data.lights.new('D22S0 lateral window','AREA');li=bpy.data.objects.new(data.name,data);s.collection.objects.link(li)
li.location=center+Vector((.14,-.12,.08));li.rotation_euler=(center-li.location).to_track_quat('-Z','Y').to_euler();data.shape='DISK';data.energy=5;data.size=.055
bpy.context.view_layer.update();manifest['side_light']=dump_light(li)
render('02-original-side')
mt=left.material_slots[0].material.copy();left.material_slots[0].material=mt;node=next(n for n in mt.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
sock=node.inputs['Base Color'];mt.node_tree.links.remove(sock.links[0]);sock.default_value=(.35,.35,.35,1)
render('03-eye-neutral-side')
(out/'measurements.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
