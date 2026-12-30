"""Read-only evaluated attachment ownership / first-exit / exact native payload, model-only."""
import bpy,sys,hashlib,json,argparse
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

def sha(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def quant(q):return dict(zip(('min','p05','p50','p95','max'),map(float,np.quantile(q,[0,.05,.5,.95,1])))) if len(q) else {}
def arrays(o):
 d=o.data;n=np.array([len(c.points)for c in d.curves],dtype='<i4');assert len(n) and (n==n[0]).all()
 Q=np.empty((len(d.points),3),dtype='<f4');R=np.empty(len(Q),dtype='<f4');d.attributes['position'].data.foreach_get('vector',Q.ravel());d.attributes['radius'].data.foreach_get('value',R)
 assert all(abs(float(o.matrix_world[i][j])-float(i==j))<1e-7 for i in range(4)for j in range(4));return Q.reshape(-1,n[0],3),R.reshape(-1,n[0]),n
class Mesh:
 def __init__(self,o):
  e=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=e.to_mesh();m.calc_loop_triangles();self.name=o.name
  self.V=np.asarray([tuple(e.matrix_world@v.co)for v in m.vertices],dtype='<f8');self.T=np.asarray([tuple(t.vertices)for t in m.loop_triangles],dtype='<i4');e.to_mesh_clear();self.tree=BVHTree.FromPolygons(self.V.tolist(),self.T.tolist(),all_triangles=True)
  self.signature=sha(self.V.tobytes()+self.T.tobytes());self.topology=sha(self.T)
 def nearest(self,p):return self.tree.find_nearest(p)
 def ray(self,a,b):
  delta=b-a;L=delta.length;return self.tree.ray_cast(a,delta.normalized(),L) if L>1e-10 else (None,None,None,None)
def choose_layer(scene):
 bpy.context.window.scene=scene
 for n in ('Daylight | dressed study','Daylight | portrait study'):
  if n in scene.view_layers:bpy.context.window.view_layer=scene.view_layers[n];break
 bpy.context.view_layer.update()
def root_interface(scene,prefix):
 choose_layer(scene);get=lambda n:scene.objects[prefix+' | '+n];names=('FaceFit and folded lid margins','Cranial vault and cervical support','External pinna R','External pinna L');mesh={n:Mesh(get(n))for n in names};ans={'scene':scene.name,'carrier':{n:{'surface_sha':m.signature,'topology_sha':m.topology,'vertices':len(m.V),'triangles':len(m.T)}for n,m in mesh.items()},'layers':{}}
 for label in ('Scalp','Lashes','Brows'):
  o=get(label+' • strand groom');Q,R,C=arrays(o);choices=names[:2] if label=='Scalp' else names[:1];owners=Counter();own_signed=defaultdict(list);own_exit=defaultdict(list);near_second=[];exit_missing=[];triangles=defaultdict(Counter)
  for i,P in enumerate(Q):
   a,b=Vector(P[0]),Vector(P[1]);nearest=sorted([(mesh[n].nearest(a),n)for n in choices],key=lambda t:t[0][3]);(hit,normal,idx,d),owner=nearest[0];sgn=(a-hit).dot(normal)
   owners[owner]+=1;own_signed[owner].append(sgn*1000);triangles[owner][int(idx)]+=1
   _,_,_,raydist=mesh[owner].ray(a,b)
   if raydist is None:exit_missing.append(i)
   else:own_exit[owner].append(raydist*1000)
   if len(nearest)>1:near_second.append((nearest[1][0][3]-d)*1000)
  att=o.data.attributes.get('d210_lock_tone');tone=None
  if att:
   v=np.empty(len(att.data),dtype='<f4');att.data.foreach_get('value',v);tone=sha(v)
  ans['layers'][label]={'curves':len(Q),'points':int(Q.size//3),'positions_sha256':sha(Q),'radii_sha256':sha(R),'topology_sha256':sha(C),'root_sha256':sha(Q[:,0]),'first_two_sha256':sha(Q[:,:2]),'tone_sha256':tone,'root_owner_counts':dict(owners),'root_signed_mm_by_owner':{n:quant(v)for n,v in own_signed.items()},'owner_occupied_triangle_counts':{n:len(v)for n,v in triangles.items()},'first_exit_distance_mm_by_owner':{n:quant(v)for n,v in own_exit.items()},'no_first_exit_on_nearest_owner_count':len(exit_missing),'no_first_exit_indices':exit_missing[:30],'nearest_alternative_distance_delta_mm':quant(near_second),'within_alternate_delta_1mm_count':sum(x<1 for x in near_second),'within_alternate_delta_3mm_count':sum(x<3 for x in near_second)}
 return ans
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--scene-index',type=int,required=True);p.add_argument('--prefix',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--expected-sha',required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath);h=hashlib.sha256(src.read_bytes()).hexdigest();assert h==a.expected_sha and a.out.resolve()!=src.resolve();s,=[s for s in bpy.data.scenes if s.name.startswith(f'{a.scene_index:02d} |')];r=root_interface(s,a.prefix);r['source_sha256']=h;a.out.write_text(json.dumps(r,ensure_ascii=False,indent=2));print('ROOT_INTERFACE_COMPLETE',flush=True)
