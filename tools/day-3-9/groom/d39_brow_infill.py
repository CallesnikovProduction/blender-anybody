from __future__ import annotations
import bpy, numpy as np, hashlib, sys
from pathlib import Path
from mathutils import Vector
for p in Path(__file__).resolve().parents:
    if (p/'day-3-3/groom/d33_facial_groom.py').is_file():
        sys.path.insert(0,str(p/'day-3-3/groom'));sys.path.insert(0,str(p/'day-3-4/groom'));break
from d33_facial_groom import Surface,eye_names
from d34_layered_hair import Carrier,ROLES,FACE,choose

def _sha(a): return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def _attr(d,name,dim=1,typ='<f4'):
 a=d.attributes[name]; x=np.empty((len(a.data),dim),dtype=typ);a.data.foreach_get('vector'if dim==3 else 'value',x.ravel());return x
def _read(o):
 assert o.type=='CURVES' and all(abs(float(o.matrix_world[i][j])-float(i==j))<1e-7 for i in range(4)for j in range(4))
 d=o.data;N=np.asarray([len(c.points)for c in d.curves],dtype='<i4');assert len(N) and np.all(N==N[0])
 attr={a.name:_attr(d,a.name,3 if a.data_type=='FLOAT_VECTOR'else 1,'<i4'if a.data_type=='INT'else '<f4')for a in d.attributes}
 return attr['position'].reshape(-1,N[0],3),attr['radius'].reshape(-1,N[0]),N,attr

def _guard(p,r,face,skin,eyes,safety):
 q=[Vector(x)for x in p];h,n,i,d=face.nearest(q[0]);n=n if n.y<=0 else -n
 if (q[0]-h).dot(n)>=0 or not face.axis(q[0],q[1]): return None
 sm=em=1.
 for j in range(len(p)-1):
  rad=float(max(r[j],r[j+1]));a,b=q[j],q[j+1]
  if eyes.hit(a,b)or not eyes.capsule(a,b,rad+safety):return None
  em=min(em,min(eyes.tree.find_nearest(a.lerp(b,k/8))[3]for k in range(9))-rad)
  if j:
   if skin.hit(a,b)or not skin.capsule(a,b,rad+safety):return None
   sm=min(sm,min(skin.tree.find_nearest(a.lerp(b,k/8))[3]for k in range(9))-rad)
 return sm,em

def apply_brow_infill(scene,prefix,config,source_scene,source_prefix):
 assert scene!=source_scene and scene.name.startswith('25 |')
 choose(source_scene);src=Surface([source_scene.objects[source_prefix+' | '+FACE]])
 choose(scene);get=lambda n:scene.objects[prefix+' | '+n];o=get('Brows • strand groom');d=o.data
 assert len(o.users_scene)==1 and d.users==1 and len(d.materials)==1
 face=Surface([get(FACE)]);skin=Carrier([get(n)for n in ROLES[:5]]);eyes=Carrier([scene.objects[n]for s in 'RL'for n in eye_names(prefix,s)])
 P,R,N,A=_read(o);old=_read(source_scene.objects[source_prefix+' | Brows • strand groom'])
 assert np.array_equal(P,old[0]) and np.array_equal(R,old[1]) and all(np.array_equal(A[k],old[3][k])for k in A)
 assert set(A)=={'position','radius','d33_attach_triangle','d33_attach_bary','d33_attach_inset','d33_along','d33_side','d33_region','d33_group'}
 assert np.array_equal(face.T,src.T);idx=A['d33_attach_triangle'][:,0];assert np.array_equal(face.V[face.T[idx]],src.V[src.T[idx]])
 B=A['d33_attach_bary'];Q=(face.V[face.T[idx]]*B[:,:,None]).sum(1);t=A['d33_along'][:,0];side=A['d33_side'][:,0]
 gain=float(config['gain']);assert .10<=gain<=.20
 safety=float(config.get('safety_mm',.02))*.001;sep_frac=float(config.get('min_spacing_fraction',.42))
 bins=np.linspace(0,1,11);weights=np.asarray(config.get('bin_weights',[.50,1,1.15,1.18,1.16,1.10,.96,.75,.45,.2]),float)
 assert weights.shape==(10,) and np.all(weights>=0)
 newP=[];newR=[];newattrs={k:[]for k in A if k not in ('position','radius')};reports=[]
 donor_lift={}
 def lift(i):
  if i not in donor_lift:
   out=[]
   for p in P[i,1:]:
    h=face.ray(float(p[0]),float(p[2]))
    if h is None:return None
    out.append(float(h[0].y-p[1]))
   donor_lift[i]=np.asarray(out)
  return donor_lift[i]
 for si in (0,1):
  ids=np.flatnonzero(side==si);q=Q[ids][:,[0,2]];ts=t[ids];Nt=len(ids);want=int(round(Nt*gain));dist=np.linalg.norm(q[:,None]-q[None,:],axis=2);np.fill_diagonal(dist,np.inf);near=dist.min(1);med=float(np.median(near));cut=sep_frac*med
  oldbins=np.minimum(9,np.searchsorted(bins,ts,side='right')-1);nc=np.bincount(oldbins,minlength=10)
  target=want*nc*weights/(nc@weights);quota=np.floor(target).astype(int);rank=np.argsort(-(target-quota),kind='stable');quota[rank[:want-int(quota.sum())]]+=1
  flow=P[ids,-1][:,[0,2]]-P[ids,0][:,[0,2]];flow=flow/np.linalg.norm(flow,axis=1)[:,None]
  pairs=set()
  for i in range(Nt):
   for j in np.argsort(dist[i])[:10]:
    ii,jj=sorted((int(i),int(j)))
    if dist[ii,jj]>med*6.5 or abs(ts[ii]-ts[jj])>.065 or flow[ii]@flow[jj]<.62:continue
    pairs.add((ii,jj))
  candidates=[]
  for i,j in sorted(pairs):
   for f in (.35,.5,.65):
    xy=(1-f)*q[i]+f*q[j];along=float((1-f)*ts[i]+f*ts[j]);ib=min(9,int(along*10));candidates.append((int(ids[i]),int(ids[j]),float(f),xy,along,ib))
  assert len(candidates)>want
  X=np.asarray([c[3]for c in candidates]);bucket=np.asarray([c[-1]for c in candidates]);gap=np.linalg.norm(X[:,None]-q[None,:],axis=2).min(1);used=np.zeros(len(X),bool);accepted=np.zeros(10,int);margins=[];minspace=[];reject=0;added_before=len(newP)
  for ib in range(10):
   while accepted[ib]<quota[ib]:
    possible=np.flatnonzero((bucket==ib)&(~used)&(gap>=cut))
    if not len(possible):raise RuntimeError('Brow infill spacing/section quota exhausted')
    k=int(possible[np.argmax(gap[possible])]);used[k]=True
    i,j,f,xy,along,ib0=candidates[k];li,lj=lift(i),lift(j)
    h=face.ray(float(xy[0]),float(xy[1]))
    if h is None or li is None or lj is None:reject+=1;continue
    p,n,ti,_=h
    if not np.array_equal(face.V[face.T[ti]],src.V[src.T[ti]]):reject+=1;continue
    inset=float((1-f)*A['d33_attach_inset'][i,0]+f*A['d33_attach_inset'][j,0]);rad=((1-f)*R[i]+f*R[j]).astype('<f4')
    pp=np.empty_like(P[i]);pp[0]=p-n*inset
    interp=(1-f)*P[i]+f*P[j];lift0=(1-f)*li+f*lj;okay=True
    for jj in range(1,len(rad)):
     xx,zz=float(interp[jj,0]),float(interp[jj,2]);g=face.ray(xx,zz)
     if g is None or abs(float(g[1].y))<.25:okay=False;break
     adj=(max(float(rad[max(0,jj-1):min(len(rad),jj+2)].max())+safety+.00006,0.))/abs(float(g[1].y))
     dy=max(float(lift0[jj-1]),adj)
     pp[jj]=(xx,float(g[0].y)-dy,zz)
    if not okay:reject+=1;continue
    xyz=pp[:,[0,2]];limits=P[ids][:,:,[0,2]].reshape(-1,2)
    if np.any(xyz.min(0)<limits.min(0)-.00006)or np.any(xyz.max(0)>limits.max(0)+.00006):reject+=1;continue
    check=_guard(pp,rad,face,skin,eyes,safety)
    if check is None:reject+=1;continue
    tr,ba,ins=face.attachment(p,n,ti,inset)
    newP.append(pp);newR.append(rad);newattrs['d33_attach_triangle'].append([tr]);newattrs['d33_attach_bary'].append(ba);newattrs['d33_attach_inset'].append([ins]);newattrs['d33_along'].append([along]);newattrs['d33_side'].append([si]);newattrs['d33_region'].append([3]);newattrs['d33_group'].append([-1])
    accepted[ib]+=1;margins.append(check);minspace.append(float(gap[k]));gap=np.minimum(gap,np.linalg.norm(X-xy,axis=1))
  assert len(newP)-added_before==want
  reports.append({'side':si,'old':Nt,'added':want,'bins_old':nc.tolist(),'bins_added':accepted.tolist(),'rejected_candidate_attempts':reject,'min_root_infill_spacing_model_mm':float(min(minspace)*1000),'median_prior_nearest_model_mm':med*1000,'minimum_distal_skin_clearance_model_mm':float(np.min(np.asarray(margins)[:,0])*1000),'minimum_ocular_clearance_model_mm':float(np.min(np.asarray(margins)[:,1])*1000)})
 pp=np.asarray(newP,dtype='<f4');rr=np.asarray(newR,dtype='<f4');mat=d.materials[0]
 if len(newP)==0:raise RuntimeError('No valid brow infill')
 d.add_curves([int(N[0])]*len(pp))
 d.attributes['position'].data.foreach_set('vector',np.concatenate((A['position'],pp.reshape(-1,3))).ravel())
 d.attributes['radius'].data.foreach_set('value',np.concatenate((A['radius'],rr.reshape(-1,1))).ravel())
 for k,val in newattrs.items():
  a=d.attributes[k];x=np.asarray(val,dtype=A[k].dtype);a.data.foreach_set('vector'if x.shape[1]==3 else 'value',np.concatenate((A[k],x)).ravel())
 bpy.context.view_layer.update()
 P2,R2,N2,A2=_read(o);assert len(P2)==len(P)+len(pp) and all(np.array_equal(A2[k][:len(A[k])],A[k])for k in A) and d.materials[0]==mat
 assert np.array_equal(P2[len(P):],pp) and np.array_equal(R2[len(R):],rr)
 return {'decision':'GENERATION_TECH_PASS','old_curves':len(P),'new_curves':len(P2),'old_payload_prefix_exact':True,'position_sha256':_sha(P2),'radius_sha256':_sha(R2),'new_roots_sha256':_sha(pp[:,0]),'report':reports,'material_same_id':True,'method':'Gap-directed model-native root convex interpolation, local native comb trajectory and taper, projected section envelope preserved, same old fibers/material; actual native segment axis and adaptive max-radius+0.02mm clearance, intentional root exit exempt only skin first segment.'}

def apply_brows(scene,prefix,config):
    source=next(s for s in bpy.data.scenes if s.name.startswith('22 |'))
    return apply_brow_infill(scene,prefix,config,source,'D36')
