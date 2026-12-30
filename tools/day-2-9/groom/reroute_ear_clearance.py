"""Bounded local reroute of unchanged G2 follicles around the declared final static ear meshes.
No scalp change outside affected fibers. Root and last point fixed; no hidden deletion.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parent))
from d29_native_groom import Surface,picks,statistics,smooth
def data(o):
 d=o.data;n=np.asarray([len(c.points)for c in d.curves]);V=np.empty(len(d.points)*3,dtype='<f4');R=np.empty(len(d.points),dtype='<f4')
 d.attributes['position'].data.foreach_get('vector',V);d.attributes['radius'].data.foreach_get('value',R)
 return n,V.reshape(-1,3),R
def relevant_ears(surface_map,arc,radius,margin=.00008):
 """Exact axis, sampled thickness with optional additional safety margin, no untested global sign."""
 result={}
 for name,ear in surface_map.items():
  L,H=ear.bounds();segments=[]
  for k,(a,b) in enumerate(zip(arc,arc[1:])):
   rr=float(max(radius[k],radius[k+1]))+margin
   aa=np.asarray(a);bb=np.asarray(b)
   if np.any(np.minimum(aa,bb)-rr>H) or np.any(np.maximum(aa,bb)+rr<L):continue
   if ear.collision(a,b) is not None or min(ear.nearest(a.lerp(b,t))[3]for t in (0,.2,.4,.6,.8,1))<rr:segments.append(k)
  if segments:result[name]=segments
 return result
def scan_all(ears,V,R,starts,ends,margin=.00008):
 radii=np.maximum(R[:-1],R[1:])+margin;lo=np.minimum(V[1:],V[:-1])-radii[:,None];hi=np.maximum(V[1:],V[:-1])+radii[:,None]
 valid=np.ones(len(V)-1,dtype=bool);valid[ends[:-1]-1]=False
 problems={};counts={}
 for n,ear in ears.items():
  L,H=ear.bounds();ids=np.flatnonzero(valid&np.all((lo<=H)&(hi>=L),axis=1));hit_n=near_n=0
  for i in ids:
   A,B=Vector(V[i]),Vector(V[i+1]);hit=ear.collision(A,B) is not None
   near=min(ear.nearest(A.lerp(B,t))[3]for t in (0,.2,.4,.6,.8,1))<float(radii[i])
   hit_n+=hit;near_n+=near
   if hit or near:
    ci=int(np.searchsorted(starts,i,side='right')-1);si=int(i-starts[ci])
    problems.setdefault(ci,{}).setdefault(n,[]).append(si)
  counts[n]={'broad_segments':len(ids),'axis_intersections':hit_n,'sampled_under_margin':near_n}
 return problems,counts
def reroute_ears(scene,scalp_name='D29 | Scalp • strand groom',face_name='D29 | FaceFit and folded lid margins',support_name='D29 | Cranial vault and cervical support',ear_names=('D29 | External pinna R','D29 | External pinna L')):
 bpy.context.window.scene=scene;bpy.context.view_layer.update()
 ob=scene.objects[scalp_name];counts,V,R=data(ob)
 starts=np.r_[0,np.cumsum(counts)[:-1]];ends=np.cumsum(counts);N=V.copy()
 ear_map={n:Surface([scene.objects[n]])for n in ear_names}
 skin=Surface([scene.objects[n]for n in (face_name,support_name,*ear_names)])
 before,bc=scan_all(ear_map,V,R,starts,ends);unresolved={};new_skin=[];root_bad=[];maxdx=[]
 for i,problem in before.items():
  l,h=starts[i],ends[i];original=[Vector(v)for v in V[l:h]];cur=[q.copy()for q in original]
  for phase in range(4):
   for n,js in problem.items():
    L,H=ear_map[n].bounds();side=1 if (L[0]+H[0])>0 else -1
    target=float(H[0]+.0012+phase*.0003 if side>0 else L[0]-.0012-phase*.0003)
    low=max(1,min(js));high=min(len(cur)-2,max(js)+1)
    for k in range(max(1,low-3),min(len(cur)-1,high+4)):
     w=1 if low<=k<=high else smooth(1-max(low-k,k-high,0)/4)
     dx=(target-cur[k].x)*side
     if dx>0:cur[k].x+=side*dx*w
   problem=relevant_ears(ear_map,cur,R[l:h])
   if not problem:break
  if problem:unresolved[i]=problem
  crossings=picks(skin,cur,0)
  for j in crossings:
   if j>0:new_skin.append([i,j])
  if not crossings or crossings[0]!=0:root_bad.append(i)
  N[l:h]=np.asarray([tuple(q)for q in cur],dtype='<f4')
  maxdx.append(max((u-v).length for u,v in zip(original,cur)))
 assert np.array_equal(N[starts],V[starts]) and np.array_equal(N[ends-1],V[ends-1])
 after,ac=scan_all(ear_map,N,R,starts,ends)
 decision='HOLD' if unresolved or after or new_skin or root_bad else 'EAR_CLEARANCE_PASSED'
 # Exact data remains editable. No source disk save unless caller explicitly uses its own output.
 ob.data.attributes['position'].data.foreach_set('vector',N.reshape(-1))
 return {'decision':decision,'curves_total':len(counts),'points_total':len(V),'affected_curves':len(before),'unresolved_curves':len(set(unresolved)|set(after)),
         'new_skin_distal_collisions':new_skin,'first_exit_lost':root_bad,'before':bc,'after':ac,
         'moved_control_count':int(np.sum(np.linalg.norm(N-V,axis=1)>1e-8)),
         'movement_world':statistics(maxdx),'root_positions_exact':True,'last_point_positions_exact':True,
         'original_position_sha256':hashlib.sha256(V.tobytes()).hexdigest(),'new_position_sha256':hashlib.sha256(N.tobytes()).hexdigest(),
         'unchanged_radius_sha256':hashlib.sha256(R.tobytes()).hexdigest(),
         'scope':'Only affected curves near ears moved lateral outside ear AABB with smooth neighboring decay; 0.08 mm extra sampled clearance margin. No deletion, no root or final point moves. Tested piecewise centerline, not spline or animation.'}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--expected-sha',required=True)
 a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);here=Path(__file__).resolve().parent
 assert a.out.resolve()!=a.report.resolve() and not a.out.exists() and not a.report.exists()
 assert a.out.suffix=='.blend' and a.report.suffix=='.json'
 source=Path(bpy.data.filepath);sha=hashlib.sha256(source.read_bytes()).hexdigest();assert sha==a.expected_sha
 scene=next(s for s in bpy.data.scenes if s.name.startswith('15'))
 result=reroute_ears(scene);result['source_sha256']=sha
 a.report.write_text(json.dumps(result,ensure_ascii=False,indent=2))
 bpy.ops.wm.save_as_mainfile(filepath=str(a.out.resolve()),compress=True)
 print('REROUTE_READY',result['decision'])
