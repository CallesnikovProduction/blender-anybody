"""All local scalp centerline segments near the supplied exact pinnae: no asset edits."""
import argparse,hashlib,json,sys
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parent))
from d29_native_groom import Surface,statistics
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--ear-file',type=Path);p.add_argument('--expected-sha');p.add_argument('--obstacle',action='append',default=[]);a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
out=a.out.resolve();assert out.suffix=='.json' and not out.exists()
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
s=next(x for x in bpy.data.scenes if x.name.startswith('15'));bpy.context.window.scene=s
names=a.obstacle or ['D29 | External pinna R','D29 | External pinna L']
if a.ear_file:
 assert sha(a.ear_file)==a.expected_sha
 with bpy.data.libraries.load(str(a.ear_file),link=False) as (src,dst):
  assert set(names)<=set(src.objects);dst.objects=list(names)
 obj=dict(zip(names,dst.objects));c=bpy.data.collections.new('ear contact transient');s.collection.children.link(c)
 for o in obj.values():c.objects.link(o)
else:obj={n:s.objects[n]for n in names}
bpy.context.view_layer.update()
d=s.objects['D29 | Scalp • strand groom'].data
c=np.array([len(x.points)for x in d.curves]);ends=np.cumsum(c);starts=np.r_[0,ends[:-1]]
Q=np.empty(len(d.points)*3,dtype='<f4');R=np.empty(len(d.points),dtype='<f4');d.attributes['position'].data.foreach_get('vector',Q);d.attributes['radius'].data.foreach_get('value',R)
V=Q.reshape(-1,3);radii=np.maximum(R[:-1],R[1:]);lo=np.minimum(V[1:],V[:-1])-radii[:,None];hi=np.maximum(V[1:],V[:-1])+radii[:,None]
valid=np.ones(len(V)-1,dtype=bool);valid[ends[:-1]-1]=False
answer={'groom_sha256':sha(Path(bpy.data.filepath)),'alternate_pinna_sha256':sha(a.ear_file) if a.ear_file else None,'groom_position_sha256':hashlib.sha256(Q.tobytes()).hexdigest(),'ears':{}}
for n,o in obj.items():
 surface=Surface([o]);L,H=surface.bounds();ids=np.flatnonzero(valid&np.all((lo<=H)&(hi>=L),axis=1))
 hits=[];margin=[];min_distance=[]
 for i in ids:
  curve=int(np.searchsorted(starts,i,side='right')-1);j=int(i-starts[curve])
  A=Vector(V[i]);B=Vector(V[i+1])
  if surface.collision(A,B):hits.append([curve,j])
  dist=min(surface.nearest(A.lerp(B,t))[3]for t in (0,.25,.5,.75,1))
  min_distance.append(dist)
  if dist<radii[i]:margin.append([curve,j,float(dist*1000),float(radii[i]*1000)])
 answer['ears'][n]={'all_broad_phase_segments':len(ids),'axis_collision_count':len(hits),'axis_hits':hits[:30],
                  'under_radius_margin_count':len(margin),'under_radius_examples':margin[:30],'sampled_nearest_mm':statistics(np.asarray(min_distance)*1000)}
answer['decision']='HOLD' if any(e['axis_collision_count'] or e['under_radius_margin_count'] for e in answer['ears'].values()) else 'NO_CONTACT_FOUND'
answer['method']='AABB expanded by actual maximum endpoint radius; full local piecewise axis ray and 5 samples per segment for thick-margin. No proof of spline/animation.'
out.write_text(json.dumps(answer,ensure_ascii=False,indent=2));print('EAR_CONTACT_DONE',answer['decision'])
