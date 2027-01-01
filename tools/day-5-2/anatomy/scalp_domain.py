"""Native scalp carrier geometry and conservative union-of-states clearance.
Only evaluated native surfaces enter the collision oracle. This is a static
sampled-pose certificate, not a dynamic attachment/animation assertion.
A complete existing scalp polyline is checked at maximum endpoint radius.
Private native arrays and state schedule are externally provided.
"""
from pathlib import Path
from itertools import product
import sys,hashlib,json,argparse,collections
import numpy as np
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
F='FaceFit and folded lid margins'
SKIN=(F,'External pinna R','External pinna L','Bust underside closure')
EYES=('Ocular outer envelope R','Ocular outer envelope L')
LAYERS=('Scalp','Brows','Lashes')
CROWN='D33 | Upper cranial volume • posterior balance'

def digest(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sha(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()
def choose(s):
 bpy.context.window.scene=s;bpy.context.window.view_layer=s.view_layers['Daylight | dressed study'];bpy.context.view_layer.update()
def findscene(i):return next(s for s in bpy.data.scenes if s.name.startswith(f'{i:02d} |'))
def obj(s,p,k):return s.objects[p+' | '+k]
def readmesh(o):
 e=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=e.to_mesh()
 try:
  m.calc_loop_triangles();P=np.array([tuple(e.matrix_world@v.co)for v in m.vertices],dtype='<f8');T=np.array([tuple(x.vertices)for x in m.loop_triangles],dtype='<i4');M=np.array([m.polygons[j.polygon_index].material_index for j in m.loop_triangles],dtype='<i4');return P,T,M
 finally:e.to_mesh_clear()
def readgroom(o):
 assert o.type=='CURVES' and np.array_equal(np.asarray(o.matrix_world),np.eye(4)) and o.data.surface is None and not o.modifiers and not o.animation_data
 d=o.data;N=np.asarray([len(x.points)for x in d.curves],dtype='<i4');assert len(N)>0 and np.all(N==N[0]);P=np.empty((len(d.points),3),dtype='<f4');R=np.empty(len(d.points),dtype='<f4');d.attributes['position'].data.foreach_get('vector',P.ravel());d.attributes['radius'].data.foreach_get('value',R)
 A={}
 for a in d.attributes:
  if a.name in ('position','radius'):continue
  if a.data_type not in ('FLOAT','FLOAT_VECTOR','INT','BOOLEAN','FLOAT2','FLOAT_COLOR','BYTE_COLOR'):continue
  k={'FLOAT':'value','INT':'value','BOOLEAN':'value','FLOAT_VECTOR':'vector','FLOAT2':'vector','FLOAT_COLOR':'color','BYTE_COLOR':'color'}[a.data_type];A[a.name]=np.asarray([getattr(v,k)if k=='value'else tuple(getattr(v,k))for v in a.data])
 return P.reshape(len(N),N[0],3),R.reshape(len(N),N[0]),N,A
def unit(a):
 n=np.linalg.norm(a,axis=-1,keepdims=True);assert np.min(n)>1e-15;return a/n
def frame(t):
 u=unit(t[:,1]-t[:,0]);n=unit(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]));v=np.cross(n,u);return np.stack((u,v,n),axis=2)
class Clearance:
 """Triangle-soup union, exact model surface samples. Nearest distance is
 1-Lipschitz; recursive max-endpoint radius certificate rejects unresolved
 subsegments. Start inside/outside anchoring is a separate root test."""
 def __init__(self,Q):
  Q=np.asarray(Q,dtype=np.float64);assert Q.ndim==3 and Q.shape[1:]==(3,3) and len(Q)>0
  V=Q.reshape(-1,3);T=np.arange(len(V),dtype=np.int32).reshape(-1,3)
  self.lo=V.min(0);self.hi=V.max(0);self.tree=BVHTree.FromPolygons(V.tolist(),T.tolist(),all_triangles=True)
 def hit(self,a,b):
  a,b=Vector(a),Vector(b);d=b-a;return d.length>1e-10 and self.tree.ray_cast(a,d.normalized(),d.length)[0]is not None
 def sign(self,p):
  p=Vector(p);q,n,i,d=self.tree.find_nearest(p);return (p-q).dot(n),d,q,n,i
 def capsule(self,a,b,r):
  # Independent reimplementation of project frozen conservative bound:
  # true native BVH nearest + 0.2um floating guard, hold uncertain <8um.
  a,b=Vector(a),Vector(b);stack=[(a,b)]
  while stack:
   a,b=stack.pop();mid=(a+b)*.5;h=(b-a).length*.5;near=self.tree.find_nearest(mid,float(r+h+2e-7))
   if near[0]is None:continue
   d=near[3]
   if d<=r+2e-7:return False
   if d>r+h+2e-7:continue
   if h<.000008:return False
   stack.append((a,mid));stack.append((mid,b))
  return True
def soup(meshes):return np.concatenate([v[t]for v,t,m in meshes.values()])
def candidate_segments(P,R,Q,skin_root_exception=True):
 a=P[:,:-1].reshape(-1,3);b=P[:,1:].reshape(-1,3);r=np.maximum(R[:,:-1],R[:,1:]).ravel();lo=np.minimum(a,b)-r[:,None]-2e-7;hi=np.maximum(a,b)+r[:,None]+2e-7;L=Q.min(1);H=Q.max(1)
 I=np.flatnonzero(np.all((lo<=H.max(0))&(hi>=L.min(0)),axis=1));out=[]
 if skin_root_exception:I=I[I%(P.shape[1]-1)!=0]
 # Exact swept capsule AABB / actual triangle candidate, no nearest-only guess.
 for k in range(0,len(I),256):
  J=I[k:k+256];ok=np.any(np.all((lo[J,None,:]<=H[None,:,:])&(hi[J,None,:]>=L[None,:,:]),axis=2),axis=1);out.extend(J[ok].tolist())
 return np.asarray(out,dtype=np.int64)
def check_union(P,R,Q):
 if len(Q)==0:return {'candidate_segments':0,'axis':0,'capsule':0,'axis_examples':[],'capsule_examples':[]}
 C=Clearance(Q);ids=candidate_segments(P,R,Q);ns=P.shape[1]-1;ax=[];cp=[]
 for ii in ids:
  i,j=divmod(int(ii),ns);a,b=P[i,j:j+2];r=float(max(R[i,j:j+2]))
  if C.hit(a,b):ax.append((i,j))
  if not C.capsule(a,b,r):cp.append((i,j))
 return {'candidate_segments':len(ids),'axis':len(ax),'capsule':len(cp),'axis_examples':ax[:20],'capsule_examples':cp[:20]}
def full_physical(P,R,skin,eye):
 X=Clearance(np.concatenate([skin,eye]));S=Clearance(skin);E=Clearance(eye);root=[];lost=[];eye0=[];axis=[];cap=[];tested=0
 for i,(p,r) in enumerate(zip(P,R)):
  if i%5000==0:print('FULL_PHYSICAL',i,len(P),flush=True)
  sg,*_=S.sign(p[0]);root.append(sg*1000)
  if not S.hit(p[0],p[1]):lost.append(i)
  if E.hit(p[0],p[1])or not E.capsule(p[0],p[1],float(max(r[:2]))):eye0.append(i)
  rm=np.maximum(r[:-1],r[1:]);lo=np.minimum(p[:-1],p[1:])-rm[:,None];hi=np.maximum(p[:-1],p[1:])+rm[:,None];js=np.flatnonzero(np.all((lo<=X.hi)&(hi>=X.lo),1))
  for j in js:
   if j==0:continue
   tested+=1
   if X.hit(p[j],p[j+1]):axis.append((i,int(j)))
   if not X.capsule(p[j],p[j+1],float(rm[j])):cap.append((i,int(j)))
 return {'root_signed_mm':[float(min(root)),float(max(root))],'bad_roots':sum(not(-1.<=x<=.10)for x in root),'lost_exit':len(lost),'root_eye':len(eye0),'tested_segments':tested,'axis':len(axis),'capsule':len(cap),'axis_examples':axis[:20],'capsule_examples':cap[:20]}
def root_replay(P,A,V,T):
 ids=A['d33_attach_triangle'].reshape(-1).astype(int);owners=A['d33_attach_owner'].reshape(-1);assert np.all(owners==0) and np.min(ids)>=0 and np.max(ids)<len(T)
 b=A['d33_attach_bary'];o=A['d33_attach_local_offset'];q=V[T[ids]];q0=(q*b[:,:,None]).sum(1);FF=frame(q);r=q0+np.einsum('nij,nj->ni',FF,o);e=np.linalg.norm(P[:,0]-r,axis=1)
 return ids,{'root_local_frame_replay_max_mm':float(e.max()*1000),'bary_sum_max_error':float(np.max(abs(b.sum(1)-1))),'bary_min':float(b.min()),'ordered_host_count':int(len(np.unique(ids))), 'frame_det_range':[float(np.linalg.det(FF).min()),float(np.linalg.det(FF).max())]}
def main():
 p=argparse.ArgumentParser()
 for k in ('expected-sha','states','out','domain'):p.add_argument('--'+k,required=True)
 p.add_argument('--scene',type=int,required=True);p.add_argument('--prefix',required=True);p.add_argument('--full',action='store_true');p.add_argument('--source-native',default=None)
 c=p.parse_args(sys.argv[sys.argv.index('--')+1:]);assert digest(bpy.data.filepath)==c.expected_sha
 s=findscene(c.scene);choose(s);g={k:readgroom(obj(s,c.prefix,k+' • strand groom'))for k in LAYERS};P,R,N,A=g['Scalp'];base={k:readmesh(obj(s,c.prefix,k))for k in SKIN+EYES}
 for role in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle'):
  for side in 'RL':assert obj(s,c.prefix,role+' '+side).hide_render
 for side in 'RL':
  o=obj(s,c.prefix,'Ocular outer envelope '+side);assert not o.hide_render and not o.hide_viewport
 V,T,M=base[F];ids,root=root_replay(P,A,V,T);assert root['root_local_frame_replay_max_mm']<.001
 K=obj(s,c.prefix,F).data.shape_keys.key_blocks;save={k.name:float(k.value)for k in K if k.name!='Basis'};assert save[CROWN]==1.
 stlist=json.load(open(c.states))['states'];old=np.load(c.source_native)if c.source_native else None
 rows=[];tri_union=[];parents=[];sids=[];stateP=[];hs=T[np.unique(ids)]
 # Preserve all actual legacy alternatives in separate evidence records.
 # Only a native root-compatible state may enter a static attached certificate.
 for i,st in enumerate(stlist):
  for n,v in save.items():K[n].value=st.get(n,v)
  choose(s);cur={k:readmesh(obj(s,c.prefix,k)) for k in SKIN+EYES};v,t,m=cur[F]
  assert np.array_equal(t,T) and np.array_equal(m,M)
  assert all(all(np.array_equal(x,y)for x,y in zip(cur[k],base[k]))for k in cur if k!=F)
  if old is not None:assert np.array_equal(v,old[F+'__state_'+str(i)+'__P']),('archive state mismatch',i)
  d=np.linalg.norm(v[hs]-V[hs],axis=2);compatible=not np.any(d)
  delta=np.flatnonzero(np.any(v[T]!=V[T],axis=(1,2)))
  row={'state_id':i,'state':st,'host_compatible':bool(compatible),'moved_host_parents':int(np.any(d>0,axis=1).sum()),'max_host_delta_mm':float(d.max()*1000),'changed_face_parents':int(len(delta))}
  if compatible and len(delta):
   tri_union.append(v[T[delta]]);parents.extend(delta.tolist());sids.extend([i]*len(delta))
  rows.append(row);stateP.append(v);print('CARRIER_STATE',row,flush=True)
 for n,v in save.items():K[n].value=v
 choose(s);assert all(np.array_equal(x,y) for x,y in zip(readmesh(obj(s,c.prefix,F)),base[F]))
 if tri_union:
  Q=np.concatenate(tri_union);_,keep=np.unique(Q.reshape(len(Q),9),axis=0,return_index=True);Q=Q[keep];parents=np.asarray(parents)[keep];sids=np.asarray(sids)[keep]
 else:Q=np.zeros((0,3,3));parents=np.zeros(0,int);sids=np.zeros(0,int)
 skin=soup({k:base[k] for k in SKIN});eye=soup({k:base[k] for k in EYES})
 # Native model units sectional front envelope, only an advisory ray chart.
 # Collision proof must use full selected surface + exact changed-state union.
 C=Clearance(np.concatenate([skin,eye,Q]));xs=[-75,-65,-55,-45,-35,-25,-15,0,15,25,35,45,55,65,75];zs=[-80,-60,-40,-20,0,20,40,60,80,100,110];chart=[]
 for z in zs:
  Y=[]
  for x in xs:
   h,_,_,_=C.tree.ray_cast(Vector((x*.001,-.25,z*.001)),Vector((0,1,0)),.5)
   Y.append(None if h is None else float(h.y*1000))
  chart.append(Y)
 report={'input_sha':c.expected_sha,'root':root,'state_count':len(rows),'states':rows,'compatible_states':sum(r['host_compatible']for r in rows),'state_union_unique_triangles':len(Q),'state_union_bounds_mm':None if not len(Q)else [(Q.min((0,1))*1000).tolist(),(Q.max((0,1))*1000).tolist()],'neutral_mesh_hashes':{k:[sha(v),sha(t),sha(m)]for k,(v,t,m)in base.items()},'scalp_native':[sha(P),sha(R),sha(ids)],'advisory_front_envelope_y_mm':{'x_mm':xs,'z_mm':zs,'y_front_mm':chart},'limitation':'Crown state variants with moved native host coordinates are historical unbound controls; no dynamic assertion. Candidate route must pass true selected full skin + active eye surfaces and every compatible state changed triangle. Front ray chart not sufficient collision proof.'}
 report['union_baseline']=check_union(P,R,Q)
 # First proximal root segment may intentionally intersect skin. Additional
 # compatible states cannot silently add a new proximal intersection.
 if len(Q):
  C0=Clearance(Q);I=candidate_segments(P[:,:2],R[:,:2],Q,False);report['union_proximal_swept_candidates']=len(I);report['union_proximal_hits']=sum(C0.hit(P[i,0],P[i,1])for i in I)
 else:report['union_proximal_swept_candidates']=report['union_proximal_hits']=0
 if c.full:report['selected_full_physical']=full_physical(P,R,skin,eye)
 report['decision']='PASS'if not (report['union_baseline']['axis']or report['union_baseline']['capsule']or report['union_proximal_hits']or (c.full and any(report['selected_full_physical'][k]for k in ('bad_roots','lost_exit','root_eye','axis','capsule'))))else'HOLD'
 np.savez_compressed(c.domain,changed_triangles=Q,changed_parent=parents,changed_state=sids,compatible_states=np.array([r['state_id']for r in rows if r['host_compatible']]),face_P=V,face_T=T,states_P=np.array(stateP),skin_triangles=skin,active_eye_triangles=eye,scalp_hosts=ids,scalp_P=P,scalp_R=R)
 report['domain_sha']=digest(c.domain);Path(c.out).write_text(json.dumps(report,indent=2)+'\n');print('DOMAIN_RESULT',report['decision'],report['compatible_states'],report['state_union_unique_triangles'],report['union_baseline'],report.get('selected_full_physical'),flush=True)
if __name__=='__main__':main()
