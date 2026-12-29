"""Fresh-process read-only mesh/scene/asset signature; -- PROGRAM OUTPUT [png]"""
import bpy,hashlib,sys,json,struct
from pathlib import Path
prog,out,*images=sys.argv[sys.argv.index('--')+1:]
out=Path(out)
def sig(obj):
    m=obj.evaluated_get(bpy.context.evaluated_depsgraph_get());mesh=m.to_mesh()
    try:
        g=hashlib.sha256(); t=hashlib.sha256()
        for v in mesh.vertices:g.update(struct.pack('<3f',*(m.matrix_world@v.co)))
        for p in mesh.polygons:t.update(struct.pack('<'+'I'*len(p.vertices),*p.vertices))
        return [len(mesh.vertices),len(mesh.polygons),g.hexdigest(),t.hexdigest()]
    finally:m.to_mesh_clear()
base=['ChippaFaceFit','GenericCraniumClosure','GenericNeckShoulderWitness']
def run(s,names):
 bpy.context.window.scene=s
 bpy.context.view_layer.update()
 return {n:sig(s.objects[n]) for n in names}
r={'active':bpy.context.scene.name,'scenes':sorted(s.name for s in bpy.data.scenes),'mesh':{},'blender':bpy.app.version_string,'weak_ids':sum(bool(i.library_weak_reference) for i in bpy.data.user_map()),'images':len(bpy.data.images),'libraries':len(bpy.data.libraries),'texts':len(bpy.data.texts),'paths':list(bpy.utils.blend_paths())}
if prog=='base': r['mesh']['base']=run(bpy.context.scene,base)
elif prog in ('B','C'):r['mesh'][prog]=run(bpy.context.scene,['ChippaFaceFit','D22B_IntegratedCervicalSupport'])
elif prog=='master':
 active=bpy.context.scene;cs={s.name[:2]:s for s in bpy.data.scenes}
 r['mesh']['base']=run(cs['03'],base);r['mesh']['B']=run(cs['01'],['ChippaFaceFit','D22 | D22B_IntegratedCervicalSupport'])
 if '06' in cs:r['mesh']['C']=run(cs['06'],['EXP C | Face','EXP C | Cervical support and linked cheek rim'])
 g=bpy.data.collections['HEAD_GUIDES']
 r['guides']={'objects':len(g.all_objects),'excluded_in_master':cs['01'].view_layers[0].layer_collection.children[g.name].exclude,'guide_scene_visible':not cs['04'].view_layers[0].layer_collection.children[g.name].exclude,'b_socket_points':len(next(o for o in g.all_objects if o.name.startswith('G | neck inlet |')).data.splines[0].points)}
 r['native_layers']=list(cs['03'].view_layers.keys());bpy.context.window.scene=active
 if images:
    s=cs['01'];bpy.context.window.scene=s; s.render.resolution_x=490;s.render.resolution_y=566;s.render.resolution_percentage=100;s.cycles.samples=16;s.cycles.seed=17;s.cycles.use_denoising=False;s.render.threads_mode='FIXED';s.render.threads=2;s.render.filepath=str(Path(images[0]).resolve());bpy.ops.render.render(write_still=True)
out.write_text(json.dumps(r,ensure_ascii=False,indent=2))
