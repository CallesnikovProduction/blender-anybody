import bpy,numpy as np,json,sys
from pathlib import Path
from mathutils import Vector
p=Path(__file__).parent;sys.path.insert(0,str(p))
from anterior_eye import world,tris,tree,cast_hits
s=next(s for s in bpy.data.scenes if s.name.startswith('18 |'));bpy.context.window.scene=s;bpy.context.view_layer.update()
out={}
for side in 'RL':
 C=s.objects['D32 | Corneal shell '+side];I=s.objects['D32 | Iris diaphragm '+side];v=world(C);f=tris(C);P=world(I);F=tris(I)
 t=tree(v,f);fac=F[np.max(F,axis=1)<16*128];Q=P[fac];x=np.concatenate((P,Q.mean(1),(Q[:,0]+Q[:,1])*.5,(Q[:,1]+Q[:,2])*.5,(Q[:,2]+Q[:,0])*.5))
 ids=[];ds=[];sign=[]
 for q in x:
  y,n,j,d=t.find_nearest(Vector(q));sg=float((Vector(q)-y).dot(n));ds.append(d);sign.append(sg)
 neg=np.flatnonzero(np.asarray(sign)<=0)
 ids=np.unique(np.r_[np.arange(len(P)),neg])
 cnt=np.array([[len(cast_hits(t,x[i],a,.10))%2 for a in ((.47,.79,.395),(-.58,.72,.36),(.29,.65,-.71))] for i in ids],int)
 major=cnt.sum(1)>=2
 out[side]={'samples':len(x),'nearest_distance_mm':np.percentile(np.asarray(ds)*1e3,[0,1,10,50,90,100]).tolist(),'nearest_negative_n':len(neg),'parity_sample_n':len(ids),'inside_majority_n':int(major.sum()),'direction_disagreement_n':int(np.count_nonzero((cnt.sum(1)>0)&(cnt.sum(1)<3))),'inside_negative_n':int(sum(major[k] and i in set(neg) for k,i in enumerate(ids))),'inside_vertex_n':int(sum(major[k] and i<len(P) for k,i in enumerate(ids)))}
 print(side,out[side],flush=True)
(p/'clearance-parity.json').write_text(json.dumps(out,indent=2))
