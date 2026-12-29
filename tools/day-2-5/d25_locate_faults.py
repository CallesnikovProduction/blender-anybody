"""Triage, no modifications. Find where front layer fails and reconstruct same-ray positions."""
import math,json,sys,numpy as np,bpy
from pathlib import Path
from mathutils.bvhtree import BVHTree
root=Path(sys.argv[-1]);a=json.loads((root/'F-geometry-index.json').read_text())
e=next(s for s in bpy.data.scenes if s.name.startswith('08 |'));f=next(s for s in bpy.data.scenes if s.name.startswith('10 |'))
def capture(ob):
 d=ob.data
 return BVHTree.FromPolygons([ob.matrix_world@v.co for v in d.vertices],[tuple(p.vertices) for p in d.polygons],all_triangles=True)
fo=f.objects['F25 | FaceFit and folded lid margins']; key=fo.data.shape_keys.key_blocks[1]
v=np.array([list((fo.matrix_world@p.co)*1000.) for p in key.data])
g=capture(fo)
for s in 'RL':
 q=a['optical_parts'][s];axis=np.array(q['axis_world_xyz_mm']);xz=axis[[0,2]]
 r=next(g for g in fo.vertex_groups if g.name=='E24 '+s+' | rim')
 p=[w.index for w in fo.data.vertices if any(b.group==r.index for b in w.groups)];roi=v[p]
 eyes={'E':capture(e.objects['E24 | Optical shell '+s]), **{k:capture(f.objects['F25 | '+x+' '+s]) for k,x in [('s','Scleral volume'),('c','Corneal shell'),('i','Iris diaphragm'),('p','Pupil baffle')]}}
 def ray(f,p,d):
  h,n,i,z=f.ray_cast(p,d,.35)
  return [z*1000.,list(np.array(h)*1000.)] if h is not None else None
 loops=[]
 for yaw,pitch in [(-58,0),(-39,21)]:
  az,el=map(math.radians,(yaw,pitch));d=np.array((math.sin(az)*math.cos(el),-math.cos(az)*math.cos(el),math.sin(el)))
  hr=np.array((-d[1],d[0],0.));hr/=np.linalg.norm(hr);u=np.cross(d,hr)
  q=roi-axis;poly=np.column_stack((q@hr,q@u));lo=poly.min(0);hi=poly.max(0)
  V,U=np.meshgrid(np.linspace(lo[1]-1.,hi[1]+1.,98),np.linspace(lo[0]-.9,hi[0]+.9,144));qs=np.stack((U.ravel(),V.ravel()),axis=1)
  xyz=(axis+qs[:,0,None]*hr+qs[:,1,None]*u+d*130)/1000.
  sv=np.roll(poly,-1,axis=0);ev=sv-poly;pt=np.where(abs(ev[:,1])<1e-8,1e-8,ev[:,1]);turn=((poly[:,1][None,:]>qs[:,1,None])!=(sv[:,1][None,:]>qs[:,1,None]))
  inside=((np.sum(turn & (qs[:,0,None]<poly[:,0][None,:]+ev[:,0][None,:]*(qs[:,1,None]-poly[:,1][None,:])/pt[None,:]),axis=1)%2)==1)
  for pos,p0 in zip(qs[inside],xyz[inside]):
   if ray(g,p0,-d) is None and not any(ray(eyes[key],p0,-d) is not None for key in ['s','c']):
    h=ray(eyes['E'],p0,-d)
    if h:loops.append([yaw,pitch,list(pos), h, float(np.linalg.norm(np.array(h[1])[[0,2]]-xz))])
 print('GAPS',s,loops,flush=True)
 counts={}
 for rad in [.6,1.3,2.1,2.50,2.90,3.35,3.80,4.0,4.20,4.30,4.36,4.8,5.3,5.75,6.00]:
  rays=[]
  for t in np.linspace(0,math.tau,64,endpoint=False):
   pt=xz+rad*np.array([math.cos(t),math.sin(t)]);p0=(pt[0]/1000,-.165,pt[1]/1000)
   hit={}
   for k in ['s','i','p']:
    u=ray(eyes[k],p0,(0,1,0))
    if u is not None:hit[k]=u[0]
   u=ray(g,p0,(0,1,0))
   if u is not None:hit['skin']=u[0]
   f0=min(hit,key=hit.get) if hit else 'miss';raw={k:t for k,t in hit.items() if k!='skin'};f1=min(raw,key=raw.get) if raw else 'miss'
   rays.append([f0,f1])
  counts[str(rad)]={k:sum(x[0]==k for x in rays) for k in ['s','i','p','skin','miss']}
  counts[str(rad)]['p_nonoccluded_if_skin_hidden']=sum(x[1]=='p' for x in rays)
 print('OPTIC BORE FIRST',s,counts,flush=True)
 (root/('F-debug-'+s+'.json')).write_text(json.dumps({'near_side_missing':loops,'radial_with_and_without_skin':counts},indent=2))
