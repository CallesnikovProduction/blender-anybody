"""Exact evaluated horizontal sections through the native iris-bore axes.
No reference images or calibration. Input and output are explicit private paths.
Model-only units: millimetres. The section shows geometric meshes, not refracted rays.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--sha',required=True);p.add_argument('--out',required=True,type=Path)
p.add_argument('--take',action='append',nargs=2,required=True,metavar=('SCENE_INDEX','PREFIX'))
a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
src=Path(bpy.data.filepath);assert hashlib.sha256(src.read_bytes()).hexdigest()==a.sha and not a.out.exists()
def triangles(o):
 ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=ev.to_mesh()
 try:
  m.calc_loop_triangles();P=np.array([ev.matrix_world@v.co for v in m.vertices],float);F=np.array([tuple(t.vertices) for t in m.loop_triangles],int)
  return P,F
 finally:ev.to_mesh_clear()
def axis_frame(I):
 assert len(I)==4096,'Expected native iris rings; update explicitly for alternative topology'
 center=I[:128].mean(0);axis=center-I[-128:].mean(0);axis/=np.linalg.norm(axis)
 U=np.cross([0.,0.,1.],axis);U/=np.linalg.norm(U);V=np.cross(axis,U)
 return center,U,V,axis
def slice_mesh(P,F,c,U,V,axis):
 Q=P-c;coord=np.column_stack((Q@U,-Q@axis,Q@V))*1000
 out=[]
 for t in F:
  X=coord[t];z=X[:,2]
  if z.min()>1e-6 or z.max()<-1e-6:continue
  pts=[]
  for i in range(3):
   j=(i+1)%3;a,b=X[i],X[j]
   if abs(a[2])<=1e-6:pts.append(a[:2])
   if a[2]*b[2]<-1e-12:pts.append((a+(b-a)*(a[2]/(a[2]-b[2])))[:2])
  if len(pts)<2:continue
  unique=[]
  for q in pts:
   if not any(np.linalg.norm(q-r)<1e-5 for r in unique):unique.append(q)
  if len(unique)<2:continue
  for j in range(1,len(unique)):
   q,r=unique[0],unique[j]
   if max(q[0],r[0])<-20 or min(q[0],r[0])>20 or max(q[1],r[1])<-8 or min(q[1],r[1])>16:continue
   if np.linalg.norm(q-r)>1e-5:out.append([q.tolist(),r.tolist()])
 return out
allout={}
for ix,prefix in a.take:
 s=next(s for s in bpy.data.scenes if s.name.startswith(f'{int(ix):02d} |'));bpy.context.window.scene=s;bpy.context.window.view_layer=s.view_layers['Daylight | no groom'];bpy.context.view_layer.update()
 d={}
 for side in ('R','L'):
  meshes={role:triangles(s.objects[f'{prefix} | {role} {side}']) for role in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle')}
  meshes['FaceFit and folded lid margins']=triangles(s.objects[f'{prefix} | FaceFit and folded lid margins'])
  c,U,V,x=axis_frame(meshes['Iris diaphragm'][0])
  d[side]={'axis':x.tolist(),'center':c.tolist(),'sections':{role:slice_mesh(P,F,c,U,V,x) for role,(P,F) in meshes.items()}}
 allout[ix]=d
a.out.write_text(json.dumps({'source_sha':a.sha,'takes':allout,'units':'model-mm','scope':'horizontal true triangle-plane geometry at iris-bore center, not optical ray path'},separators=(',',':')))
