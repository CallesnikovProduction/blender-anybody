"""Read-only old vs current optical/skin sampled lash clearances and scalp tone.
No input references, no asset mutation, no continuous swept envelope guarantee.
"""
import bpy,sys,argparse,hashlib,json
from pathlib import Path
import numpy as np
from mathutils import Vector

def sha(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def snap(scene,prefix):
 bpy.context.window.scene=scene
 if 'Daylight | dressed study' in scene.view_layers:bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study']
 bpy.context.view_layer.update();get=lambda n:scene.objects[prefix+' | '+n]
 from mathutils.bvhtree import BVHTree
 def bvh(o):
  e=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=e.to_mesh();m.calc_loop_triangles();V=np.asarray([tuple(e.matrix_world@v.co)for v in m.vertices],dtype='<f8');T=np.asarray([tuple(t.vertices)for t in m.loop_triangles],dtype='<i4');e.to_mesh_clear();return BVHTree.FromPolygons(V.tolist(),T.tolist(),all_triangles=True),sha(V.tobytes()+T.tobytes())
 names=[n+' '+s for n in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle')for s in 'RL'];surfaces={n:bvh(get(n))for n in names};skin,skin_sha=bvh(get('FaceFit and folded lid margins'))
 def arrays(o):
  d=o.data;c=np.array([len(x.points)for x in d.curves],dtype='<i4');assert len(c) and np.all(c==c[0]);P=np.empty((len(d.points),3),dtype='<f4');R=np.empty(len(P),dtype='<f4');d.attributes['position'].data.foreach_get('vector',P.ravel());d.attributes['radius'].data.foreach_get('value',R);return P.reshape(-1,int(c[0]),3),R.reshape(-1,int(c[0])),c
 P,R,C=arrays(get('Lashes • strand groom'));res={'scene':scene.name,'positions_sha256':sha(P),'radii_sha256':sha(R),'skin_sha256':skin_sha,'sampled_optical_surface_margins':{},'known_skin_cases':[]}
 # Precompute all fixed segment samples and max endpoint native radii.
 T=np.array([0.,.25,.5,.75,1.]);samples=(P[:,:-1,None,:]+(P[:,1:,None,:]-P[:,:-1,None,:])*T[None,None,:,None]).reshape(-1,3);rad=np.repeat(np.maximum(R[:,:-1],R[:,1:]).ravel(),5);K=P.shape[1]-1
 for name,(surface,h)in surfaces.items():
  ds=np.asarray([surface.find_nearest(Vector(q))[3]for q in samples]);margin=ds-rad;j=int(np.argmin(margin));i,seg,t=np.unravel_index(j,(len(P),K,5));res['sampled_optical_surface_margins'][name]={'mesh_sha256':h,'samples':int(len(ds)),'min_clearance_mm':float(margin[j]*1000),'min_distance_at_clearance_mm':float(ds[j]*1000),'max_endpoint_radius_mm':float(rad[j]*1000),'curve':int(i),'segment':int(seg),'fraction':float(T[t]),'under_radius_count':int(np.count_nonzero(margin<0)),'p05_clearance_mm':float(np.quantile(margin,.05)*1000)}
 for i,j in ((133,1),(135,1)):
  a,b=map(Vector,P[i,j:j+2]);radius=max(R[i,j:j+2]);vals=[(t,skin.find_nearest(a.lerp(b,t))[3])for t in T];t,d=min(vals,key=lambda q:q[1]);axis=skin.ray_cast(a,(b-a).normalized(),(b-a).length)[0] is not None;res['known_skin_cases'].append({'curve':i,'segment':j,'fraction':float(t),'distance_mm':d*1000,'max_radius_mm':float(radius*1000),'deficit_mm':float((radius-d)*1000),'axis_hit':axis})
 scalp=get('Scalp • strand groom');att=scalp.data.attributes['d210_lock_tone'];tone=np.empty(len(att.data),dtype='<f4');att.data.foreach_get('value',tone);res['scalp_tone_sha256']=sha(tone);res['scalp_tone_count']=len(tone);res['scalp_material_names']=[m.name for m in scalp.data.materials if m];return res
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--old-index',type=int,default=16);p.add_argument('--new-index',type=int,default=18);p.add_argument('--old-prefix',default='D210');p.add_argument('--new-prefix',default='D32');p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);h=hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest();assert h==a.expected_sha;get=lambda n:next(x for x in bpy.data.scenes if x.name.startswith(f'{n:02d} |'));A=snap(get(a.old_index),a.old_prefix);B=snap(get(a.new_index),a.new_prefix);out={'source_sha256':h,'baseline':A,'candidate':B,'method':'Actual native fixed 5-point per-segment nearest optical surface minus maximum endpoint radius. Includes first root segment for eye clearance. Exact legacy skin samples separately. Static discrete samples only.'};a.out.write_text(json.dumps(out,ensure_ascii=False,indent=2));print('D32_LASH_MARGIN_DELTA',flush=True)
