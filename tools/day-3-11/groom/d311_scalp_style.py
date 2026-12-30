"""Root-preserving broad section-layer native scalp styling. Static only."""
from __future__ import annotations
import numpy as np,bpy,json,math,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for role in ('day-3-3/groom','day-3-4/groom','day-3-9/groom'):sys.path.insert(0,str(ROOT/role))
from d34_layered_hair import Carrier,ROLES,FACE,SUPPORT,HAIR,choose,native,contacts,repair,material,sha,smooth,stats
from d39_brow_infill import _read

def config_dict(c):return json.loads(Path(c).read_text())if isinstance(c,(str,Path))else dict(c)

def layered_design(P,face,support,c):
 q=P.astype(float);n,K,_=q.shape; W=face.hi[0]-face.lo[0];xc=.5*(face.lo[0]+face.hi[0]);yc=.5*(face.lo[1]+support.hi[1])
 root=q[:,0];h=(root[:,2]-root[:,2].min())/np.ptp(root[:,2]);t=np.arange(K)/(K-1);out=q.copy()
 mid=q[:,int(round(.50*(K-1)))];phi=np.arctan2(mid[:,0]-xc,-(mid[:,1]-yc));side=np.where(mid[:,0]>=xc,1.,-1.)
 front=smooth((np.cos(phi)+.15)/.78);fav=.5+.5*side*float(c['sweep_side'])
 num=int(c['sections']);phase=(phi+np.pi)/(2*np.pi)*num+.52*(h-.5)+.13*np.sin(3*phi+.6)
 gids=np.floor(phase).astype(int)%num;sub=phase-np.floor(phase)
 a0=smooth((t-.18)/.37);a1=smooth((t-.59)/.41)
 top=smooth((h-.53)/.44);arch=smooth((t-.055)/.13)*(1-smooth((t-.23)/.25));div=np.exp(-((root[:,0]-xc)/(.38*W))**2)
 sweep=float(c['sweep_side']);lift=W*c['crown_lift']*top*(.26+.74*front)*(.45+.55*fav)
 out[:,:,2]+=lift[:,None]*arch[None,:]
 xshift=W*c['crown_sweep']*top*front*(.35+.65*div)*( .36+.64*fav)
 delta=sweep*xshift[:,None]*arch[None,:];limit=np.maximum(0.,abs(q[:,:,0]-xc)-.018*W)
 delta=np.where((side[:,None]*sweep>0),delta,np.sign(delta)*np.minimum(abs(delta),limit));out[:,:,0]+=delta
 out[:,:,1]-=W*c['crown_depth']*(top*front*(.25+.75*fav))[:,None]*arch[None,:]
 tone=np.empty(n,float);centers=[];u=np.clip((t-.34)/.66,0,1);fall=smooth((u-.22)/.78);wenv=smooth(u/.25)*(1-smooth((u-.8)/.20)*.4)
 for g in sorted(np.unique(gids)):
  ids=np.flatnonzero(gids==g); ph=float(np.angle(np.mean(np.exp(1j*phi[ids])))); fr=float(np.mean(front[ids]));gfan=.5+.5*np.cos(ph*3.4+.84)
  radial=np.array([np.sin(ph),-np.cos(ph),0.]);tg=np.array([np.cos(ph),np.sin(ph),0.]);guide=np.median(q[ids],axis=0)
  dev=q[ids]-guide[None,:,:];dr=dev@radial;dt=dev@tg
  gatherT=c['gather_tangent']*(.50*a0+.50*a1);gatherR=c['gather_radial']*(.55*a0+.45*a1)
  out[ids]-=dr[:,:,None]*gatherR[None,:,None]*radial;out[ids]-=dt[:,:,None]*gatherT[None,:,None]*tg
  wiggle=np.sin(1.34*np.pi*u+.72*g)-np.sin(.72*g)
  amp=W*c['wave']*(.45+.55*fr)*(.65+.35*gfan)
  out[ids]+=amp*wiggle[None,:,None]*wenv[None,:,None]*radial
  out[ids]+=W*c['ribbon_swing']*(.56+.44*fr)*np.sin(.90*g+.7)*np.sin(np.pi*u)[None,:,None]**2*tg
  localh=h[ids];lay=W*c['layer_height']*(.40+.60*fr)*( .45+.55*gfan)
  lay=lay*(.27+.73*localh)+W*c['layer_stagger']*np.sin(g*1.73+.3)
  out[ids,:,2]+=lay[:,None]*fall[None,:]
  arc_sign=1. if np.sin(g*1.82+.9)>.12 else -.66
  bend=arc_sign*c['tip_turn_deg']*(.44+.56*fr)*( .65+.35*gfan)*np.pi/180.
  bend_start=max(3,int(round(.70*(K-1))));base=out[ids].copy()
  for j in range(bend_start+1,K):
   dv=base[:,j]-base[:,j-1];rr=dv@radial;zz=dv[:,2];theta=bend*smooth((j-bend_start)/(K-1-bend_start))
   newr=rr*np.cos(theta)-zz*np.sin(theta);newz=rr*np.sin(theta)+zz*np.cos(theta)
   dv+=((newr-rr)[:,None]*radial);dv[:,2]+=newz-zz;out[ids,j]=out[ids,j-1]+dv
  band=np.exp(-((sub[ids]-(.40+.13*np.sin(g*1.47+.4)))/(.14+.035*fr))**2)
  tone[ids]=np.clip(.24+.14*gfan+.35*band+ .12*fr*localh+.055*np.sin(17*sub[ids]+.71*g),.035,.97)
  centers.append({'n':len(ids),'frontness':fr,'tip_turn_deg':float(bend*180/np.pi),'median_tip_z_mm':float(np.median(out[ids,-1,2])*1000)})
 z=out[:,:,2];window=smooth((z-(face.lo[2]+.35*(face.hi[2]-face.lo[2])))/(.15*W))*(1-smooth((z-(face.lo[2]+.75*(face.hi[2]-face.lo[2])))/(.14*W)))
 open_gate=front[:,None]*window*smooth((t-.20)/.16)[None,:];inward=(q[:,:,0]-out[:,:,0])*side[:,None]
 out[:,:,0]+=side[:,None]*np.maximum(0,inward)*open_gate;out[:,:2]=q[:,:2]
 return out.astype('<f4'),tone.astype('<f4'),gids,centers,W

def apply_scalp_style(scene,prefix,config):
 cfg=config_dict(config);choose(scene);get=lambda name:scene.objects[prefix+' | '+name];o=get(HAIR);d=o.data
 assert o.type=='CURVES'and len(o.users_scene)==1 and d.users==1 and not o.modifiers and not o.animation_data
 face=Carrier([get(FACE)]);support=Carrier([get(SUPPORT)]);skin=Carrier([get(FACE),get(SUPPORT)]);ob=Carrier([get(i)for i in ROLES]);P,R,N,A=_read(o)
 proposal,tone,gid,sections,W=layered_design(P,face,support,cfg);out=proposal.copy();root=[];exit_lost=[];fail=[];strength=[];fix=[];corr=[]
 for i in range(len(P)):
  if i%2500==0:print('D311_SCALP_CLEARANCE',i,'/',len(P),flush=True)
  sg,dist,_,_,_=skin.sign(P[i,0]);root.append(sg*1000)
  if not skin.hit(P[i,0],P[i,1]):exit_lost.append(i)
  a,m=contacts(out[i],R[i],ob)
  if not(a or m):strength.append(1.);continue
  pp,ok,move=repair(out[i],R[i],ob,max_shell=cfg['max_local_repair_mm']*.001)
  if ok:out[i]=pp;fix.append(i);corr.append(move*1000);strength.append(1.);continue
  for k in (.80,.60,.40,.20,0.):
   trial=(P[i]+k*(proposal[i]-P[i])).astype('<f4');a,m=contacts(trial,R[i],ob)
   if not(a or m):out[i]=trial;strength.append(k);break
  else:fail.append([i,a,m]);strength.append(-1.)
 st=np.array(strength);root=np.asarray(root);root_bad=np.flatnonzero((root>.10)|(root<-1.))
 status='PASS'if not(fail or len(root_bad)or exit_lost)and (st>=.6).mean()>=.92 and (st==0).mean()<=.02 else 'HOLD'
 assert np.array_equal(P[:,:2],out[:,:2])
 ol=np.linalg.norm(np.diff(P.astype(float),axis=1),axis=2).sum(1)*1000;nl=np.linalg.norm(np.diff(out.astype(float),axis=1),axis=2).sum(1)*1000
 rec={'decision':status,'curves':len(P),'points':int(P.size//3),'carrier_mesh_hashes':ob.marks,'input_position_sha256':sha(P),'position_sha256':sha(out),'root_first_exit_sha256':sha(out[:,:2]),'radius_sha256':sha(R),'root_signed_mm':stats(root),'root_bad_count':len(root_bad),'missing_exit_count':len(exit_lost),'full_check_failed':len(fail),'failure_examples':fail[:20],'strength_counts':{str(k):int((st==k).sum())for k in np.unique(st)},'locally_fixed':len(fix),'max_local_fix_mm':max(corr,default=0),'max_point_move_mm':float(np.linalg.norm(out-P,axis=2).max()*1000),'old_new_length_mm':[stats(ol),stats(nl)],'old_new_tip_z_mm':[stats(P[:,-1,2]*1000),stats(out[:,-1,2]*1000)],'sections':sections,'tone_sha256':sha(tone)}
 print('D311_SCALP_STYLE',rec,flush=True)
 if status!='PASS':return rec
 d.attributes['position'].data.foreach_set('vector',out.reshape(-1,3).ravel());d.update_tag();rec['material']=material(o,tone,prefix,cfg)
 mat=d.materials[0]
 for node in mat.node_tree.nodes:
  if node.type=='MIX_RGB'and node.label.startswith('Correlated'):node.inputs[0].default_value=cfg.get('fine_tone_random',.075)
  if node.type=='VALTORGB'and node.label.startswith('Dark individual root'):
   elements=node.color_ramp.elements;elements[1].position=.125;elements[2].position=.38
 P2,R2,N2,A2=_read(o);assert np.array_equal(P2,out)and np.array_equal(R2,R)and np.array_equal(N2,N)and all(np.array_equal(A[k],A2[k])for k in A if k not in ('position','d34_lock_tone'))
 return rec
