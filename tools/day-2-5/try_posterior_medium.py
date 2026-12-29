"""One-variable F2 scene-11 test: effective aqueous/cornea boundary on existing posterior faces.
No shape, orientation, studio, exposure, or other material change. Front and sidewall retain F2.
Run inside Blender 4.3: --python try_posterior_medium.py -- F2.blend TRIAL.blend
"""
import argparse,hashlib,json,math,sys
from pathlib import Path
import bpy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('dest',type=Path)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);s,d=a.source.resolve(),a.dest.resolve()
assert s!=d and not d.exists()
with s.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='fc141c6a777730809b71b3515bb1f2c05e81d12405b935b12a0e18c66ef64624'
bpy.ops.wm.open_mainfile(filepath=str(s),load_ui=False,use_scripts=False)
sc=next(x for x in bpy.data.scenes if x.name.startswith('11 |'))
# Native lens topological order: 128 angles; one front apex + 27 rings;
# one lateral lip ring, 27 posterior rings + apex. 2 buried junction belts stay unaltered.
sector=128; first_back_ring=1+28*sector; last_front_polygon=sector+26*2*sector
first_posterior_face=last_front_polygon+4*sector
n_external=1.376;n_internal=1.336
by_eye={}
for eye in 'RL':
 obj=sc.objects['Head F25 | Corneal shell '+eye]; old_mesh=obj.data; cornea_mat=obj.material_slots[0].material
 assert len(old_mesh.vertices)==2+55*sector and len(old_mesh.polygons)==10*sector+50*2*sector
 assert len(old_mesh.materials)==1 and len(obj.material_slots)==1
 inner=cornea_mat.copy();inner.name='D25 F3 | Effective posterior aqueous boundary '+eye
 glass=[n for n in inner.node_tree.nodes if n.type=='BSDF_GLASS'];assert len(glass)==1
 assert abs(glass[0].inputs['IOR'].default_value-n_external)<1e-5
 glass[0].inputs['IOR'].default_value=n_external/n_internal
 # Independent object data in the disposable Scene 11 copy. Scene 10 is untouched.
 mesh=old_mesh.copy();obj.data=mesh
 assert obj.material_slots[0].material==cornea_mat
 mesh.materials.append(inner)
 fv=old_mesh.polygons; index_set=[]
 for poly in mesh.polygons:
  belongs=all(k>=first_back_ring for k in poly.vertices)
  assert (poly.index>=first_posterior_face)==belongs
  if belongs:
   assert poly.normal.y>0, (eye, poly.index, poly.normal[:])
   poly.material_index=1;index_set.append(poly.index)
 assert len(index_set)==6784
 assert all(tuple(x.co)==tuple(y.co) for x,y in zip(old_mesh.vertices,mesh.vertices))
 assert all(tuple(x.vertices)==tuple(y.vertices) for x,y in zip(old_mesh.polygons,mesh.polygons))
 by_eye[eye]={'posterior_material_polygons':len(index_set),'front_and_lip_polygons':len(mesh.polygons)-len(index_set),'geometry_byte_equivalent_in_memory':True}
assert not bpy.data.images and not bpy.data.libraries and not bpy.data.texts and not bpy.utils.blend_paths()
sc['D25 F3 hypothesis']='Boundary approximation only, not a closed aqueous medium. External 1.376 maintained; posterior uses ratio 1.376/1.336.'
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(d),relative_remap=True,compress=True)
(d.parent/'posterior-medium.json').write_text(json.dumps({'air':1,'cornea':n_external,'aqueous_proxy':n_internal,'posterior_ratio':n_external/n_internal,'posterior_air_critical_deg':math.degrees(math.asin(1/n_external)),'posterior_aqueous_critical_deg':math.degrees(math.asin(n_internal/n_external)),'component_scene_unchanged':True,'eyes':by_eye},indent=2)+'\n')
