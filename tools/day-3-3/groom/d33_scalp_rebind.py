"""Transfer existing C1 scalp roots and initial arches to same-index evaluated head.
Generic model-only static rebind, not new hairstyle or photo-derived adjustment.
API apply_scalp_rebind(scene,prefix,old_scene_index=16,old_prefix='D210').
Only isolated target Curves modified after complete actual contact guard passes.
"""
from __future__ import annotations
import bpy,numpy as np,hashlib,math
from mathutils import Vector,Quaternion
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform
FACE='FaceFit and folded lid margins';SUP='Cranial vault and cervical support';SCALP='Scalp • strand groom'

def sha(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def stat(a):return dict(zip(('min','p05','p50','p95','max'),map(float,np.quantile(a,[0,.05,.5,.95,1])))) if len(a)else {}
def smooth(t):t=max(0.,min(1.,t));return t*t*(3-2*t)
def choose(s):
 bpy.context.window.scene=s
 if 'Daylight | dressed study' in s.view_layers:bpy.context.window.view_layer=s.view_layers['Daylight | dressed study']
 bpy.context.view_layer.update()
class Mesh:
 def __init__(self,objects):
  V=[];F=[];self.marks={}
  for o in objects:
   ob=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=ob.to_mesh();m.calc_loop_triangles();v=np.asarray([tuple(ob.matrix_world@x.co)for x in m.vertices],dtype='<f8');f=np.asarray([tuple(t.vertices)for t in m.loop_triangles],dtype='<i4');ob.to_mesh_clear();self.marks[o.name]=sha(v.tobytes()+f.tobytes());F.extend(tuple(int(i+len(V))for i in t)for t in f);V.extend(tuple(x)for x in v)
  self.V=np.array(V);self.T=np.array(F,dtype='<i4');self.tree=BVHTree.FromPolygons(V,F,all_triangles=True);self.lo=self.V.min(0);self.hi=self.V.max(0)
 def nearest(self,p):return self.tree.find_nearest(Vector(p))
 def signed(self,p):
  p=Vector(p);q,n,idx,d=self.nearest(p);return (p-q).dot(n),d,q,n,idx
 def hit(self,a,b):
  a,b=Vector(a),Vector(b);d=b-a;return d.length>1e-10 and self.tree.ray_cast(a,d.normalized(),d.length)[0]is not None
 def under(self,a,b,r):
  a,b=Vector(a),Vector(b);return any(self.tree.find_nearest(a.lerp(b,t),float(r))[0]is not None for t in (0.,.25,.5,.75,1.))
def read(o):
 d=o.data;C=np.array([len(c.points)for c in d.curves],dtype='<i4');assert len(C) and np.all(C==C[0]);Q=np.empty((len(d.points),3),dtype='<f4');R=np.empty(len(Q),dtype='<f4');d.attributes['position'].data.foreach_get('vector',Q.ravel());d.attributes['radius'].data.foreach_get('value',R)
 tone=np.empty(len(C),dtype='<f4');d.attributes['d210_lock_tone'].data.foreach_get('value',tone);assert all(abs(float(o.matrix_world[i][j])-float(i==j))<1e-7 for i in range(4)for j in range(4));return Q.reshape(-1,C[0],3),R.reshape(-1,C[0]),C,tone

def nearest_owner(ms,p):
 return min([(m.nearest(p),i)for i,m in enumerate(ms)],key=lambda w:w[0][3])
def bary(q,tri):
 a,b,c=tri;v=np.asarray(q)-a;ab=b-a;ac=c-a;h=ab@ab;k=ab@ac;l=ac@ac;den=h*l-k*k;assert abs(den)>1e-20;y=(l*(v@ab)-k*(v@ac))/den;z=(h*(v@ac)-k*(v@ab))/den;return (float(1-y-z),float(y),float(z))

def mapped(p,old,new,changed):
 (q,no,idx,dist),owner=nearest_owner(old,p);i=old[owner].T[idx];a=old[owner].V[i];b=new[owner].V[i];move=float(np.max(changed[owner][i]));weights=bary(q,a);sd=float((Vector(p)-q).dot(no))
 if move<1e-10:return Vector(p),Quaternion(),dist,owner,idx,weights,sd,0.
 old_tri=[Vector(x)for x in a];new_tri=[Vector(x)for x in b];target=barycentric_transform(q,*old_tri,*new_tri);normal=(new_tri[1]-new_tri[0]).cross(new_tri[2]-new_tri[0]).normalized()
 if normal.dot(no)<0:normal=-normal
 rot=no.rotation_difference(normal);v=Vector(p);rel=v-q;position=target+rot@rel
 return position,rot,dist,owner,idx,weights,sd,move

def contacts(P,R,ob):
 A=np.asarray(P,dtype=float);rr=np.maximum(R[:-1],R[1:]);lo=np.minimum(A[:-1],A[1:])-rr[:,None];hi=np.maximum(A[:-1],A[1:])+rr[:,None];ids=np.flatnonzero(np.all((lo<=ob.hi)&(hi>=ob.lo),axis=1));ax=[];under=[]
 for j in ids:
  if j==0:continue
  if ob.hit(P[j],P[j+1]):ax.append(int(j))
  if ob.under(P[j],P[j+1],rr[j]):under.append(int(j))
 return ax,under

def local_repair(P,R,ob,segments,max_shift=.008):
 """One smooth bounded local contact response; root never moved."""
 source=[v.copy()for v in P];Q=[v.copy()for v in P];K=len(Q)
 for _ in range(2):
  ax,under=contacts(Q,R,ob);bad=sorted(set(ax+under));
  if not bad:return Q,True,max((a-b).length for a,b in zip(source,Q))
  moves=[Vector((0,0,0))for _ in Q]
  for j in bad:
   a,b=Q[j],Q[j+1];r=max(R[j],R[j+1]);worst=None
   for t in (0.,.25,.5,.75,1.):
    p=a.lerp(b,t);sg,dist,q,n,_=ob.signed(p)
    if worst is None or sg<worst[0]:worst=(sg,n)
   gap=max(.00025,r+.00032-worst[0]);shift=worst[1]*gap
   for k,w in [(j-2,.12),(j-1,.43),(j,1.),(j+1,1.),(j+2,.43),(j+3,.12)]:
    if 0<k<K and shift.length*w>moves[k].length:moves[k]=shift*w
  for k in range(1,K):Q[k]+=moves[k]
  if max((a-b).length for a,b in zip(source,Q))>max_shift:return source,False,0.
 ax,under=contacts(Q,R,ob);return Q,not(ax or under),max((a-b).length for a,b in zip(source,Q))

def apply_scalp_rebind(scene,prefix='D33',old_scene_index=16,old_prefix='D210'):
 if not scene.name.startswith('19 |'):raise ValueError('Only isolated target Scene19 authorized')
 oldscene=next(s for s in bpy.data.scenes if s.name.startswith(f'{old_scene_index:02d} |'));choose(oldscene);old=[Mesh([oldscene.objects[old_prefix+' | '+n]])for n in (FACE,SUP)];Q,R,C,Tone=read(oldscene.objects[old_prefix+' | '+SCALP]);choose(scene);get=lambda n:scene.objects[prefix+' | '+n];target=get(SCALP);assert len(target.users_scene)==1 and target.data.users==1;P0,R0,C0,T0=read(target);assert sha(Q)==sha(P0)and sha(R)==sha(R0)and sha(C)==sha(C0)and sha(Tone)==sha(T0),'Expected exact historical C1 payload in target before rebind'
 new=[Mesh([get(n)])for n in (FACE,SUP)];changed=[]
 for o,n in zip(old,new):
  if not np.array_equal(o.T,n.T)or len(o.V)!=len(n.V):raise ValueError('Indexed evaluated surface topology changed; require explicit mapping')
  changed.append(np.linalg.norm(n.V-o.V,axis=1))
 W=np.ptp(old[0].V[:,0]);assert max(v.max()for v in changed)<W*.22,'Deformation outside bounded supported rebind scale'
 skin=Mesh([get(FACE),get(SUP)]);ob=Mesh([get(n)for n in (FACE,SUP,'External pinna R','External pinna L','Bust underside closure')]+[get(n+' '+s)for n in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle')for s in 'RL'])
 out=np.empty_like(Q);roots=[];rootmove=[];owners=[];tri=[];bars=[];insets=[];floaters=[];buried=[];lost=[];axis=[];under=[];corrected=[];fixfail=[];pre_cross=0;pre_radius=0;max_corr=0.
 for i,arr in enumerate(Q):
  if i%2500==0:print('D33_SCALP_TRANSFER',i,'/',len(Q),flush=True)
  path=[Vector(v)for v in arr];arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(arr,axis=0),axis=1))];root,rot,dist,owner,idx,b,sd,mv=mapped(path[0],old,new,changed);owners.append(owner);tri.append(idx);bars.append(b);insets.append(-sd);rootmove.append((root-path[0]).length*1000);spring=[root];start=arc[min(7,len(arc)-1)];end=arc[min(17,len(arc)-1)]
  for j,p in enumerate(path[1:],1):
   if j>=17:spring.append(p.copy());continue
   local,_,d,_,_,_,_,lm=mapped(p,old,new,changed);fade=1-smooth((arc[j]-start)/max(end-start,1e-9));distance=1-smooth((d-W*.07)/(W*.16));local_q=p+(local-p)*(fade*distance);root_q=root+rot@(p-path[0]);root_weight=1-smooth((j-1)/5.);q=root_q.lerp(local_q,1-root_weight)
   # Initial scalp arch follows actual new surface, preserving free lengths.
   ss,dd,near,no,_=skin.signed(q)
   if ss<.00038 and j<17 and (mv>1e-8 or lm>1e-8):q=near+no*.00048
   spring.append(q)
  ck,cm=contacts(spring,R[i],ob);pre_cross+=len(ck);pre_radius+=len(cm)
  if ck or cm:
   spring,ok,move=local_repair(spring,R[i],ob,ck+cm);max_corr=max(max_corr,move);corrected.append(i)
   if not ok:fixfail.append(i)
  ck,cm=contacts(spring,R[i],ob);axis.extend([[i,k]for k in ck]);under.extend([[i,k]for k in cm]);sg,di,near,no,_=skin.signed(spring[0]);roots.append(sg*1000)
  if sg>.00010:floaters.append(i)
  if sg<-.001:buried.append(i)
  if not skin.hit(spring[0],spring[1]):lost.append(i)
  out[i]=np.asarray([tuple(x)for x in spring],dtype='<f4')
 decision='PASS_STATIC_REBIND'if not(axis or under or floaters or buried or lost or fixfail)else 'HOLD'
 result={'decision':decision,'old_positions_sha256':sha(Q),'new_positions_sha256':sha(out),'radii_sha256':sha(R),'lengths_sha256':sha(C),'tone_sha256':sha(Tone),'curves':len(Q),'points':int(out.size//3),'old_carrier':{n:list(m.marks.values())[0]for n,m in zip((FACE,SUP),old)},'new_carrier':{n:list(m.marks.values())[0]for n,m in zip((FACE,SUP),new)},'max_carrier_move_mm':{n:float(v.max()*1000)for n,v in zip((FACE,SUP),changed)},'moved_root_gt_0_01mm':sum(v>.01 for v in rootmove),'root_move_mm':stat(rootmove),'signed_root_mm':stat(roots),'floating_roots':floaters[:50],'floating_count':len(floaters),'buried_count':len(buried),'buried_roots':buried[:50],'missing_first_exit_count':len(lost),'missing_first_exit_examples':lost[:30],'distal_axis_count':len(axis),'distal_axis_examples':axis[:30],'sampled_under_radius_count':len(under),'sampled_under_radius_examples':under[:30],'pre_correction_axis_segments':pre_cross,'pre_correction_margin_segments':pre_radius,'locally_corrected_strands':len(corrected),'unresolved_strands':len(fixfail),'max_local_correction_mm':max_corr*1000,'changed_controls_count':int(np.count_nonzero(np.any(out!=Q,axis=2))),'unchanged_strands_count':int(np.count_nonzero(np.all(out==Q,axis=(1,2)))),'free_controls_17_onward_exact_count':int(np.count_nonzero(np.all(out[:,17:]==Q[:,17:],axis=2))),'method':'Same indexed face/support barycentric surface point + old signed normal inset; root-frame rotation initial arch, local surface migration faded with arclength/distance; exact C1 count/radii/tone, free lengths retained; full static piecewise axis and five-point max radius clearance against actual skin/support/ears/closure and ocular surfaces. No dynamic or continuous swept guarantee.'}
 print('D33_SCALP_DECISION',decision,'axis',len(axis),'under',len(under),'float',len(floaters),'lost',len(lost),'repaired',len(corrected),flush=True)
 if decision=='HOLD':return result
 data=target.data;data.attributes['position'].data.foreach_set('vector',out.ravel());data.update_tag()
 def attr(name,typ,a,field='value'):
  q=data.attributes.get(name)or data.attributes.new(name,typ,'CURVE');q.data.foreach_set(field,np.asarray(a).ravel())
 attr('d33_attach_owner','INT',owners);attr('d33_attach_triangle','INT',tri);attr('d33_attach_bary','FLOAT_VECTOR',bars,'vector');attr('d33_attach_inset','FLOAT',insets)
 # Preserve any tiny edge/triangle tangential offset explicitly in the evaluated
 # local triangle frame, so an attachment is reproducible even at a seam edge.
 oc=np.asarray(owners);tc=np.asarray(tri);bc=np.asarray(bars);local=np.empty((len(Q),3),dtype='<f4')
 for own in (0,1):
  ids=np.flatnonzero(oc==own);v=new[own].V[new[own].T[tc[ids]]];p=np.sum(v*bc[ids,:,None],axis=1);u=v[:,1]-v[:,0];u/=np.linalg.norm(u,axis=1)[:,None];n=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]);n/=np.linalg.norm(n,axis=1)[:,None];z=np.cross(n,u);d=out[ids,0]-p;local[ids]=np.column_stack((np.sum(d*u,axis=1),np.sum(d*z,axis=1),np.sum(d*n,axis=1)))
 attr('d33_attach_local_offset','FLOAT_VECTOR',local,'vector');result['local_attachment_offset_sha256']=sha(local);target['attachment_contract']='Same-index evaluated face/support barycentric and triangle-frame offset C1 initial arch transfer; static tested, no animation.';return result
