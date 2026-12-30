"""Read-only native diagnostic; Blender 4.3.2. Geometry/model units only."""
import bpy,numpy as np,json,hashlib
from mathutils.bvhtree import BVHTree
from pathlib import Path
w=Path(__file__).parent
s=next(s for s in bpy.data.scenes if s.name.startswith('19 |'));bpy.context.window.scene=s;bpy.context.view_layer.update();prefix='D33';o=s.objects[prefix+' | FaceFit and folded lid margins'];dg=bpy.context.evaluated_depsgraph_get()

def native(obj):
 ev=obj.evaluated_get(dg);m=ev.to_mesh();m.calc_loop_triangles();V=np.array([list(ev.matrix_world@v.co) for v in m.vertices]);T=np.array([t.vertices[:] for t in m.loop_triangles]);N=np.array([tuple(v.normal) for v in m.vertices]);ev.to_mesh_clear();return V,T,N

def tree(V,T):return BVHTree.FromPolygons(V.tolist(),T.tolist(),all_triangles=True)
def grp(n):
 g=o.vertex_groups[n];return [v.index for v in o.data.vertices if any(k.group==g.index and k.weight>0 for k in v.groups)]
def y_hit(b,x,z):
 h,n,i,d=b.ray_cast((float(x),-.2,float(z)),(0,1,0),.4);return None if h is None else float(h.y*1e3)
def overlap(A,B):return len(A.overlap(B))
V,T,N=native(o);P=V*1e3;face=tree(V,T);arrays={'face':V,'face_tri':T,'face_norm':N};report={};groups={};eyes={}
for side in ('R','L'):
 groups[side]={n:grp('E24 '+side+' | '+n) for n in ('rim','first_exterior','canthi','upper_ring1','upper_ring2','lower_ring1','lower_ring2','contact_ring2')}
 g=groups[side];R=g['rim'];can=g['canthi'];r1=set(g['upper_ring1']+g['lower_ring1']);r2=set(g['upper_ring2']+g['lower_ring2']);# native added vertices alternate ring1/ring2 for each noncanthal rim ID
 idx=[i for i in R if i not in can];a=dict(zip(idx,sorted(r1)));b=dict(zip(idx,sorted(r2)));assert len(a)==62==len(b)
 for i in can:a[i]=b[i]=i
 rr=np.array([R,[a[i] for i in R],[b[i] for i in R]])
 upper,lower=sorted([list(range(1,32)),list(range(33,64))],key=lambda q:P[rr[0,q],2].mean(),reverse=True)
 g.update(ring1=rr[1].tolist(),ring2=rr[2].tolist(),upper_k=upper,lower_k=lower)
 S={}
 for role in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle'):
  name=role+' '+side;X,Y,_=native(s.objects[prefix+' | '+name]);arrays[name.replace(' ','_')]=X;arrays[name.replace(' ','_')+'_tri']=Y;S[role]=tree(X,Y)
 curves=[]
 for ri,arc in enumerate(rr):
  q=P[arc];xz=q[:,[0,2]];area=.5*abs(np.dot(xz[:,0],np.roll(xz[:,1],1))-np.dot(xz[:,1],np.roll(xz[:,0],1)))
  curves.append({'width_mm':float(np.ptp(xz[:,0])),'height_mm':float(np.ptp(xz[:,1])),'area_mm2':float(area),'coords_mm':q.tolist()})
 probes=[]
 for k in range(64):
  for ring in range(3):
   j=rr[ring,k];p=P[j];sign=1 if k in upper else -1 if k in lower else 0
   for dz in ([0,.25,.5,1.,1.5,2.] if ring==0 else [0]):
    z=(p[2]+sign*dz)/1e3;x=p[0]/1e3;ys={k:y_hit(t,x,z) for k,t in S.items()};ys['face']=y_hit(face,x,z);op=[y for k,y in ys.items() if y is not None and k in ('Scleral volume','Corneal shell')];front=min(op) if op else None
    probes.append({'k':k,'ring':ring,'vertex':int(j),'z_step_mm':dz,'lip_y_mm':float(p[1]),'hit_y_mm':ys,'front_optical_y_mm':front,'skin_minus_optic_y_mm':None if front is None else float(p[1]-front)})
 eyes[side]={'curves':curves,'probes':probes,'contact_overlap':{k:overlap(face,v) for k,v in S.items()},'canthi_mm':P[can].tolist()}
 # true central aperture and lip width in local XZ chord-normal basis
 x=P[can][:,[0,2]];d=x[1]-x[0];chord=np.linalg.norm(d);t=d/chord;n=np.array([-t[1],t[0]]);n*=np.sign(n[1]);q=(P[rr[0]][:,[0,2]]-x.mean(0))@n
 print(side,'rim width/height/area',curves[0]['width_mm'],curves[0]['height_mm'],curves[0]['area_mm2'],'chord',chord,'max upper/lower from chord',q.max(),q.min(),'inner area',curves[2]['area_mm2'],'contact',eyes[side]['contact_overlap'],flush=True)
 for ring in range(3):
  r=[x['skin_minus_optic_y_mm'] for x in probes if x['ring']==ring and x['z_step_mm']==0 and x['k'] not in (0,32) and x['skin_minus_optic_y_mm'] is not None];print('  ring',ring,'Y distance (negative anterior)',np.percentile(r,[0,10,50,90,100]).round(3).tolist(),flush=True)
 for step in [.25,.5,1.,1.5,2.]:
  r=[x for x in probes if x['ring']==0 and x['z_step_mm']==step and x['k'] in upper and .3 < (x['k']%32)/32 < .7];print('  upper central +Z',step, 'cornea hits',sum(x['hit_y_mm']['Corneal shell'] is not None for x in r),'sclera',sum(x['hit_y_mm']['Scleral volume'] is not None for x in r),'total',len(r),flush=True)
# mouth native volume: dump neighborhood, connectivity, material mask values.
local=np.where((abs(P[:,0]-1.5)<34)&(P[:,2]<-22)&(P[:,2]>-64)&(P[:,1]<-40))[0]
E=np.array([e.vertices[:] for e in o.data.edges]);mask={n:np.array([a.value for a in o.data.attributes[n].data]) for n in ('D33_LipD','D33_UpperD','D33_LowerD')};lip=[{'id':int(i),'p_mm':P[i].tolist(),'normal':N[i].tolist(),'adj':E[np.any(E==i,axis=1)].ravel()[E[np.any(E==i,axis=1)].ravel()!=i].tolist(),**{k:float(v[i]) for k,v in mask.items()}} for i in local]
report.update(source_sha256=hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest(),scene=s.name,groups=groups,eyes=eyes,mouth=lip,face_vertices=len(V),face_tris=len(T));arrays.update(**mask)
np.savez_compressed(w/'native-features.npz',**arrays);(w/'native-features.json').write_text(json.dumps(report,indent=2));(w/'rim-contract.json').write_text(json.dumps(groups,indent=2))
