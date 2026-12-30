"""Native-only ocular cross-sections & actual contacts on accepted S16; no ref values."""
import bpy,numpy as np,json,collections,math
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
w=Path(__file__).parent;s=next(x for x in bpy.data.scenes if x.name.startswith('16 |'));bpy.context.window.scene=s;bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
def mesh(o):
 e=o.evaluated_get(dg);m=e.to_mesh();m.calc_loop_triangles();v=np.array([e.matrix_world@p.co for p in m.vertices],float);f=np.array([t.vertices[:] for t in m.loop_triangles],int);e.to_mesh_clear();return v,f
def tree(v,f):return BVHTree.FromPolygons(v,f,all_triangles=True)
def stat(x):return np.round(np.percentile(x*1e3,[0,10,50,90,100]),4).tolist()
def u(v):return v/np.linalg.norm(v)
def dt(p,O,axis,X,Z):
 q=p-O;return np.column_stack((q@X,q@Z,-q@axis))
F,T=mesh(s.objects['D210 | FaceFit and folded lid margins']);FT=tree(F,T);report={};data={}
for side in 'RL':
 m={n:mesh(s.objects[f'D210 | {n} {side}']) for n in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle','Experimental scleral cup')};S,Sf=m['Scleral volume'];C,Cf=m['Corneal shell'];I,If=m['Iris diaphragm'];P,Pf=m['Pupil baffle']
 O=I[:128].mean(0);R=I[-128:].mean(0);axis=u(O-R);X=u(np.cross([0,0,1],axis));Z=np.cross(axis,X)
 Q={k:dt(v,O,axis,X,Z) for k,(v,f) in m.items()};A={}
 for k,(v,f) in m.items():data[side+'_'+k.replace(' ','_')+'_v']=v;data[side+'_'+k.replace(' ','_')+'_f']=f
 data[side+'_basis']=np.array([O,X,Z,axis])
 # corneal chart ring indices (front pole plus 27 rings, middle 128, back reversed)
 def ringstats(p):return {'r_mm':stat(np.linalg.norm(p[:,:2],axis=1)),'depth_mm':stat(p[:,2])}
 A['bore_world_m']=O.tolist();A['axis']=axis.tolist();A['iris_bore_radius_mm']=stat(np.linalg.norm(Q['Iris diaphragm'][:128,:2],axis=1))
 A['sclera_rings']={str(i):ringstats(p) for i,p in enumerate(Q['Scleral volume'][1:-1].reshape(70,128,3))}
 A['iris_rings']={str(i):ringstats(p) for i,p in enumerate(Q['Iris diaphragm'].reshape(32,128,3))}
 A['front_cornea_rings']={str(i+1):ringstats(p) for i,p in enumerate(Q['Corneal shell'][1:3457].reshape(27,128,3))}
 A['back_cornea_rings']={str(27-i):ringstats(p) for i,p in enumerate(Q['Corneal shell'][3585:-1].reshape(27,128,3))}
 A['cornea_front_pole_mm']=(Q['Corneal shell'][0]*1e3).tolist();A['cornea_back_pole_mm']=(Q['Corneal shell'][-1]*1e3).tolist()
 # exact contact triangle/ring ownership.
 TS=tree(S,Sf);TC=tree(C,Cf);TI=tree(I,If);TP=tree(P,Pf)
 def info(T,U,faces,kind):
  p=set(T.overlap(U));ids=np.unique(faces[[i for i,j in p]].ravel()) if p else np.array([],int)
  return {'pairs':len(p),'vertex_n':len(ids),'ids':ids.tolist(),'sclera_rings':dict(collections.Counter((int(i)-1)//128 for i in ids)) if kind=='sclera' else None}
 A['sclera_skin']=info(TS,FT,Sf,'sclera');A['sclera_cornea']=info(TS,TC,Sf,'sclera');A['sclera_iris']=info(TS,TI,Sf,'sclera')
 A['cornea_skin']=info(TC,FT,Cf,'cornea');A['iris_skin']=info(TI,FT,If,'iris');A['cornea_iris']=info(TC,TI,Cf,'cornea');A['cornea_pupil']=info(TC,TP,Cf,'cornea')
 # axial segment clearance from actual iris ring toward posterior glass from behind. Identity of geometric root estimated separately.
 gap={}
 for j in range(16):
  h=[]
  for x in I[j*128:(j+1)*128]:
   q,n,i,d=TC.ray_cast(Vector(x),Vector(axis),.02)
   h.append(-1 if q is None else d)
  pos=np.array(h);good=pos>=0;gap[str(j)]={'hits':int(good.sum()),'forward_gap_mm':stat(pos[good]) if np.any(good) else None}
 A['iris_forward_to_glass']=gap
 # angular free collar opportunities: sclera exact skin contact vertices along exterior rings 29..36.
 ids=set(A['sclera_skin']['ids']);tab=[]
 for k in range(128):
  tab.append({'index':k,'ring29_36_lock':[j for j in range(29,37) if 1+j*128+k in ids]})
 A['angular_locks']=tab
 report[side]=A
 print('SIDE',side,'axis',axis,'bore',O,'front/back poles local mm',A['cornea_front_pole_mm'],A['cornea_back_pole_mm'],flush=True)
 print('CONTACT',side,{k:{z:y for z,y in v.items() if z!='ids'} for k,v in A.items() if isinstance(v,dict) and 'pairs' in v},flush=True)
 print('IRIS',side,{j:A['iris_rings'][j] for j in ('0','4','8','12','15','16','31')},'forward gaps',gap,flush=True)
 print('SC',side,{j:A['sclera_rings'][j] for j in ('0','8','12','18','24','25','26','27','28','29','30','31','32','33','34','35','36','40','48','55')},flush=True)
 print('CORNEA',side,{j:(A['front_cornea_rings'][j],A['back_cornea_rings'][j]) for j in ('1','5','10','15','20','25','27')},flush=True)
(w/'native-diagnosis.json').write_text(json.dumps(report,indent=2))
np.savez_compressed(w/'native-ocular.npz',Face=F,Face_tri=T,**data)
