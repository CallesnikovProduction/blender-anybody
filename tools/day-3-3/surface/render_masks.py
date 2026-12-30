"""Model-only material masks for actual matched images.
Native evaluated first-hit geometry, no photo inputs, no claimed radiance/AOV.
"""
import argparse,json,sys,hashlib,math
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
p=argparse.ArgumentParser();p.add_argument('--sha',required=True);p.add_argument('--meta-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--step',type=int,default=3)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath);assert hashlib.sha256(src.read_bytes()).hexdigest()==a.sha
s=next(s for s in bpy.data.scenes if s.name.startswith('19 |'));bpy.context.window.scene=s;bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
V=[];T=[];D=[]
for obj in s.objects:
 if not obj.name.startswith('D33 |') or obj.type!='MESH':continue
 # Same native fixture scope: skin roles and actual optic opaque/clear meshes.
 if not any(k in obj.name for k in ('FaceFit and folded lid margins','Cranial vault and cervical support','External pinna','Bust underside closure','Scleral volume','Iris diaphragm','Pupil baffle','Corneal shell')):continue
 ev=obj.evaluated_get(dg);mesh=ev.to_mesh(preserve_all_data_layers=True,depsgraph=dg);mesh.calc_loop_triangles()
 try:
  off=len(V);V.extend(obj.matrix_world@x.co for x in mesh.vertices)
  face='FaceFit and folded' in obj.name
  d=np.zeros((len(mesh.vertices),5))
  if face:
   for i,key in enumerate(('LipD','UpperD','LowerD','LinerD')):
    x=np.empty(len(mesh.vertices),dtype=np.float32);mesh.attributes['D33_'+key].data.foreach_get('value',x);d[:,i]=x
  for t in mesh.loop_triangles:
   ids=list(t.vertices);T.append(tuple(off+i for i in ids));D.append((face,mesh.polygons[t.polygon_index].material_index,d[ids]))
 finally:ev.to_mesh_clear()
B=BVHTree.FromPolygons(V,T,all_triangles=True);V=np.array(V)
names=['outside_or_nonface','skin_other','cheek','forehead','nose','upper_periocular','lower_periocular','liner_band','vermilion_core','vermilion_border','crease']
def ellipse(p,c,r):return np.linalg.norm((p-np.asarray(c))/np.asarray(r))<.70
a.out.mkdir(parents=True,exist_ok=True)
for f in a.meta_dir.glob('S0[234]*.camera.json'):
 j=json.loads(f.read_text());assert j['camera_settings']['projection']=='ORTHO'
 w,h=j['width'],j['height'];M=np.asarray(j['camera_matrix_world']);cam,right,up,d=[Vector(x) for x in (M[:3,3],M[:3,0],M[:3,1],-M[:3,2])]
 scale=j['span']/w;mask=np.zeros((h,w),np.uint8)
 for y in range(0,h,a.step):
  for x in range(0,w,a.step):
   o=cam+float((x+.5-w/2)*scale)*right+float((h/2-y-.5)*scale)*up
   pt,_,i,_=B.ray_cast(o,d,2.0)
   if i is None or not D[i][0]:continue
   face,slot,fields=D[i];A,C,E=V[list(T[i])];p=np.asarray(pt);ab=C-A;ac=E-A;aq=p-A
   v,z,k=ab@ab,ac@ac,ab@ac;den=v*z-k*k
   if den<=1e-30:continue
   co0,co1=aq@ab,aq@ac;u=(z*co0-k*co1)/den;v1=(v*co1-k*co0)/den
   lip,upper,lower,liner,_=np.array([1-u-v1,u,v1])@fields
   if slot==1:c=8 if lip>=.00205 else 9
   elif slot==2:c=10
   elif liner<.00112:c=7
   elif upper<.00865:c=5
   elif lower<.0038:c=6
   elif ellipse(p,(0,-.061,.004),(.020,.025,.025)):c=4
   elif ellipse(p,(0,-.041,.056),(.050,.034,.033)):c=3
   elif any(ellipse(p,(x,-.041,-.005),(.037,.028,.026)) for x in (-.046,.044)):c=2
   else:c=1
   mask[y,x]=c
 np.savez_compressed(a.out/(f.name.replace('.camera.json','.npz')),mask=mask)
(a.out/'summary.json').write_text(json.dumps({'source_sha':a.sha,'step':a.step,'names':names,'scope':__doc__},indent=2)+'\n')
