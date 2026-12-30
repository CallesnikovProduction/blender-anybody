"""Static native Curves design: section-coherent swept, layered shoulder-length style.
No external assets or photo coordinates. Explicit private config selects style.
Requires isolated scene copy and actual evaluated attachment surface. Call
apply_hair_style(scene, prefix, config). No history or other objects modified.
"""
from __future__ import annotations
import bpy, hashlib, json, math
import numpy as np
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree

FACE='FaceFit and folded lid margins'; SUPPORT='Cranial vault and cervical support'; HAIR='Scalp • strand groom'
ROLES=(FACE,SUPPORT,'External pinna R','External pinna L','Bust underside closure')+tuple(n+' '+s for n in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle') for s in 'RL')

def sha(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def smooth(x):x=np.clip(x,0.,1.);return x*x*(3-2*x)
def stats(a):return dict(zip(('min','p05','p50','p95','max'),map(float,np.quantile(a,[0,.05,.5,.95,1])))) if len(a) else {}
def choose(scene):
 bpy.context.window.scene=scene
 if 'Daylight | dressed study' in scene.view_layers:bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study']
 bpy.context.view_layer.update()
class Carrier:
 def __init__(self,objects):
  vv=[];tt=[];self.marks={}
  for o in objects:
   ob=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=ob.to_mesh();m.calc_loop_triangles();v=np.asarray([tuple(ob.matrix_world@x.co)for x in m.vertices],dtype='<f8');f=np.asarray([tuple(t.vertices)for t in m.loop_triangles],dtype='<i4');ob.to_mesh_clear();self.marks[o.name]=sha(v.tobytes()+f.tobytes());tt.extend(tuple(int(i+len(vv))for i in t)for t in f);vv.extend(tuple(x)for x in v)
  self.v=np.asarray(vv);self.t=np.asarray(tt,dtype='<i4');self.lo=self.v.min(0);self.hi=self.v.max(0);self.tree=BVHTree.FromPolygons(vv,tt,all_triangles=True)
 def sign(self,p):
  p=Vector(p);q,n,i,d=self.tree.find_nearest(p);return (p-q).dot(n),d,q,n,i
 def hit(self,a,b):
  a,b=Vector(a),Vector(b);d=b-a;return d.length>1e-10 and self.tree.ray_cast(a,d.normalized(),d.length)[0]is not None
 def capsule(self,a,b,r):
  # Conservative distance Lipschitz certificate on straight control segments.
  # Exact axis cast performed separately; max endpoint radius bounds linear taper.
  # Last uncertain bands below 0.008 model-mm are held, not silently accepted.
  a,b=Vector(a),Vector(b);stack=[(a,b)]
  while stack:
   a,b=stack.pop();mid=(a+b)*.5;h=(b-a).length*.5
   near=self.tree.find_nearest(mid,float(r+h+2e-7))
   if near[0] is None:continue
   d=near[3]
   if d<=r+2e-7:return False
   if d>r+h+2e-7:continue
   if h<.000008:return False
   stack.append((a,mid));stack.append((mid,b))
  return True

def native(obj):
 if obj.type!='CURVES' or any(abs(float(obj.matrix_world[i][j])-float(i==j))>1e-7 for i in range(4)for j in range(4)):raise ValueError('World-axis native Curves required')
 d=obj.data;c=np.asarray([len(x.points)for x in d.curves],dtype='<i4');assert len(c) and np.all(c==c[0])and c[0]>=16
 p=np.empty((len(d.points),3),dtype='<f4');r=np.empty(len(p),dtype='<f4');d.attributes['position'].data.foreach_get('vector',p.ravel());d.attributes['radius'].data.foreach_get('value',r)
 return p.reshape(-1,c[0],3),r.reshape(-1,c[0]),c

def design(P,face,support,cfg):
 q=P.astype(np.float64);n,k,_=q.shape; W=face.hi[0]-face.lo[0];xc=.5*(face.lo[0]+face.hi[0]);yc=.5*(face.lo[1]+support.hi[1]);root=q[:,0];
 ang=np.arctan2(root[:,0]-xc,-(root[:,1]-yc));side=np.where(root[:,0]>=xc,1.,-1.);h=(root[:,2]-root[:,2].min())/np.ptp(root[:,2]);
 # Existing native flow separates rear from front; infer from actual trajectories,
 # not a guessed hairline. Smooth blend at section boundary retains density.
 front=1-smooth((q[:,-1,1]-(yc-.06*W))/(.56*W));near_top=smooth((h-.42)/.55);front_top=front*near_top
 phase=5.1*ang+1.25*h+.31*np.sin(2*ang+.8);coarse=2.8*ang+1.2*h+.48;lock=np.sin(phase);sub=np.sin(1.55*phase+.63*h)
 rng=np.random.default_rng(int(cfg['seed']));small=rng.uniform(-1,1,n)
 # Layer endpoints are grouped by direction and crown/underlayer elevation.
 # No common horizontal crop; only control positions are resampled.
 drop=(cfg['front_drop']*front+cfg['rear_drop']*(1-front)+cfg['layer_range']*(.56*lock+.31*np.sin(coarse)+.13*sub)+cfg['underlayer']*(1-h)*front+.012*small)
 z_end=face.lo[2]-W*drop
 anchor=max(5,int(round((k-1)*.31)));arc_index=np.arange(k,dtype=float);end_idx=np.empty(n)
 for i in range(n):
  z=q[i,anchor:,2]; # source is mostly descending after crown; use actual first descent past target
  ids=np.flatnonzero(z<=z_end[i]);j=anchor+int(ids[0]) if len(ids) else k-1
  j=max(anchor+3,j);za=q[i,j-1,2];zb=q[i,j,2];f=np.clip((za-z_end[i])/max(za-zb,1e-10),0,1);end_idx[i]=j-1+f if za>zb else float(j)
 iu=np.clip((arc_index-anchor)/(k-1-anchor),0,1);sid=arc_index[None,:]+(end_idx[:,None]-(k-1))*iu[None,:]
 j=np.floor(sid).astype(int);j=np.clip(j,0,k-2);f=sid-j;rows=np.arange(n)[:,None];cut=(1-f[:,:,None])*q[rows,j]+f[:,:,None]*q[rows,j+1]
 cut[:,:2]=q[:,:2];out=cut.copy()
 t=arc_index/(k-1);arch=smooth((t-.05)/.12)*(1-smooth((t-.24)/.28));fav=.5+.5*side*float(cfg['sweep_side']);lift=W*cfg['crown_lift']*(.27+.73*front_top)*(.48+.52*fav)
 # Coherent asymmetric-looking sweep (look, not anatomical asymmetry).
 # It grows from exact root exit, passing overhead rather than rotating scalp.
 center=np.exp(-((root[:,0]-xc)/(.29*W))**2);out[:,:,2]+=lift[:,None]*arch[None,:]
 out[:,:,0]+=W*cfg['part_sweep']*float(cfg['sweep_side'])*(center*front_top)[:,None]*arch[None,:]
 out[:,:,1]-=W*cfg['front_lift_depth']*front_top[:,None]*arch[None,:]
 # Flow becomes loose S sections around cheek/neck, then separate turned ends.
 # Correlated section phases create broad layers; small per-fiber variations
 # affect endpoint only, never chaotic angular root jitter.
 u=np.clip((t-.33)/.67,0,1);env=smooth(u/.24)*(1-.20*smooth((u-.76)/.24));wave=np.sin(2*math.pi*u[None,:]+.76*coarse[:,None])-.44*np.sin(.76*coarse[:,None]);
 # Radial silhouette keeps upper side away from eye; below jaw curl may turn inward.
 radial=np.column_stack((np.sin(ang),-np.cos(ang),np.zeros(n)));tangent=np.column_stack((np.cos(ang),np.sin(ang),np.zeros(n)))
 amp=W*cfg['wave_amplitude']*(.56+.44*(.5+.5*np.cos(phase)))*( .78+.22*front)
 out+=radial[:,None,:]*(amp[:,None,None]*wave[:,:,None]*env[None,:,None])
 # Slight coherent convergence towards neighboring locks without ropes; side
 # and rear retain their natural large angular coverage from original roots.
 out+=tangent[:,None,:]*(W*cfg['lock_gather']*np.sin(phase)[:,None,None]*np.sin(math.pi*u)[None,:,None]**2)
 v=smooth((u-.67)/.33);turn=np.tanh(1.7*np.sin(coarse+.71*lock+.21*sub));turn=turn*(.7+.3*front)
 out[:,:,0]+=side[:,None]*W*cfg['tip_turn']*turn[:,None]*v[None,:]**1.5
 out[:,:,1]+=W*cfg['tip_depth']*(1-2*front)[:,None]*(.62+.38*np.cos(phase))[:,None]*v[None,:]
 out[:,:,2]+=W*cfg['tip_rise']*(.42+.58*abs(turn))[:,None]*v[None,:]**2
 # Open eye and visible cheek contour: candidate does not bring the frontal
 # strand mass closer to the center than its root-compatible early route.
 eye_zone=smooth((out[:,:,2]+.32*W)/(.21*W))*(1-smooth((out[:,:,2]-.26*W)/(.16*W)))
 out[:,:,0]+=side[:,None]*W*.026*front[:,None]*eye_zone*env[None,:]
 out[:,:2]=q[:,:2]
 tone=np.clip(.43+.22*np.cos(phase+.4)+.13*np.sin(2.05*phase)+.10*sub+.17*front_top+.07*small,.025,.97).astype('<f4')
 if cfg.get('sectioned_sweep',False):
  # Second approach: actual flow across an offset root division, not just a
  # lateral uplift of the historical central part. A front-upper band on the
  # secondary side sweeps overhead toward the selected dominant style side.
  # Divergence is intentional at a part. Roots and first exit remain exact.
  band=(side!=float(cfg['sweep_side']))&(front>.72)&(near_top>.48)&(abs(root[:,0]-xc)<W*cfg['crossover_band'])
  ids=np.flatnonzero(band);print('D34_SWEPT_SECTION',len(ids),flush=True)
  if len(ids):
   blend=smooth((t-.05)/.21);cx=out[ids,:,0].copy();out[ids,:,0]=cx*(1-blend[None,:])+(2*xc-cx)*blend[None,:]
   # Loaded front lock arcs must clear actual crown, not simply reverse x
   # through the skull. Bounded raised bridge only where crossing the top.
   central=np.exp(-((out[ids,:,0]-xc)/(.265*W))**2);bridge=smooth((t-.045)/.09)*(1-smooth((t-.24)/.16));floor=support.hi[2]+W*(.041+.024*np.sin(phase[ids]));out[ids,:,2]+=np.maximum(0.,floor[:,None]-out[ids,:,2])*central*bridge[None,:]
   # lower old path is mirrored but rear sections remain distributed on both sides
   # and share the same coherent root-driven width and curl field.
  # Main near-face section: broad lock follows temple, moves inward at neck,
  # then visibly turns outward. Neighbouring groups stagger x/y and end heights.
  out_side=np.where(out[:,-1,0]>=xc,1.,-1.);section=.5+.5*np.cos(2.3*ang+1.6*h+.9);ribbon=smooth((section-.28)/.46)*front
  gate=smooth((u-.12)/.28)*(1-smooth((u-.74)/.26));turn_gate=smooth((u-.62)/.38)
  out[:,:,0]-=out_side[:,None]*W*cfg['face_lock_inset']*ribbon[:,None]*gate[None,:]
  out[:,:,1]-=W*cfg['face_lock_depth']*ribbon[:,None]*gate[None,:]
  out[:,:,0]+=out_side[:,None]*W*cfg['face_lock_turn']*ribbon[:,None]*turn_gate[None,:]**1.8
  out[:,:,2]+=W*cfg['face_lock_up']*ribbon[:,None]*turn_gate[None,:]**2
  # Transverse locks through the outer perimeter break up cylindrical wall.
  edge=smooth((u-.16)/.27)*(1-smooth((u-.89)/.11));out+=tangent[:,None,:]*(W*.025*np.sin(phase+.5)[:,None,None]*edge[None,:,None])
  # Distinct but not painted highlights on selected coherent strand ribbons.
  stripe=(.5+.5*np.sin(5.2*ang+3.1*h+.4));tone=np.clip(.27+.20*np.cos(phase)+.19*stripe+.30*ribbon+.055*small,.025,.98).astype('<f4')
  out[:,:2]=q[:,:2]
 return out.astype('<f4'),cut.astype('<f4'),tone,front,W

def contacts(path,radius,ob):
 p=np.asarray(path);r=np.maximum(radius[1:],radius[:-1]);lo=np.minimum(p[:-1],p[1:])-r[:,None];hi=np.maximum(p[:-1],p[1:])+r[:,None];ids=np.flatnonzero(np.all((lo<=ob.hi)&(hi>=ob.lo),axis=1));ax=[];bad=[]
 for j in ids:
  if j==0:continue
  if ob.hit(p[j],p[j+1]):ax.append(int(j))
  if not ob.capsule(p[j],p[j+1],float(r[j])):bad.append(int(j))
 return ax,bad

def repair(path,radius,ob,max_shell=.014):
 old=np.asarray(path).copy();q=old.astype(float);r=np.maximum(radius[1:],radius[:-1]);K=len(q)
 for attempt in range(3):
  a,m=contacts(q,radius,ob);bad=sorted(set(a+m));
  if not bad:return q.astype('<f4'),True,float(np.linalg.norm(q-old,axis=1).max())
  delta=np.zeros_like(q)
  for j in bad:
   worst=None
   for t in (0.,.125,.25,.375,.5,.625,.75,.875,1.):
    p=q[j]*(1-t)+q[j+1]*t;sg,d,near,n,_=ob.sign(p)
    if worst is None or sg<worst[0]:worst=(sg,np.asarray(n))
   gap=max(.0004,float(r[j])+.0008-worst[0]);step=worst[1]*gap
   for k,w in ((j-3,.12),(j-2,.35),(j-1,.70),(j,1.),(j+1,1.),(j+2,.70),(j+3,.35),(j+4,.12)):
    if 1<k<K and np.linalg.norm(step)*w>np.linalg.norm(delta[k]):delta[k]=step*w
  q+=delta
  if np.linalg.norm(q-old,axis=1).max()>max_shell:return old,False,0.
 a,m=contacts(q,radius,ob);return q.astype('<f4'),not(a or m),float(np.linalg.norm(q-old,axis=1).max())

def material(obj,tone,prefix,cfg):
 d=obj.data;attr=d.attributes.get('d34_lock_tone')or d.attributes.new('d34_lock_tone','FLOAT','CURVE');attr.data.foreach_set('value',tone)
 mat=bpy.data.materials.new(prefix+' | Rooted dimensional strand pigment');mat.use_nodes=True;nt=mat.node_tree;nt.nodes.clear();n=nt.nodes;L=nt.links
 out=n.new('ShaderNodeOutputMaterial');out.location=(660,0);hair=n.new('ShaderNodeBsdfHairPrincipled');hair.location=(420,0);hair.parametrization='COLOR';hair.inputs['Roughness'].default_value=cfg['roughness'];hair.inputs['Radial Roughness'].default_value=cfg['radial_roughness'];hair.inputs['Coat'].default_value=.04;hair.inputs['IOR'].default_value=1.55
 info=n.new('ShaderNodeHairInfo');info.location=(-690,-100);a=n.new('ShaderNodeAttribute');a.attribute_name='d34_lock_tone';a.label='Coherent actual strand-family tone';a.location=(-690,240)
 mix=n.new('ShaderNodeMixRGB');mix.label='Correlated highlights + individual fine variation';mix.location=(-470,200);mix.inputs[0].default_value=.17;L.new(a.outputs['Fac'],mix.inputs[1]);L.new(info.outputs['Random'],mix.inputs[2])
 ramp=n.new('ShaderNodeValToRGB');ramp.label='Illustrative cool-neutral warm lock family';ramp.location=(-240,230);ramp.color_ramp.elements[0].color=(*cfg['mid_dark'],1);ramp.color_ramp.elements[-1].color=(*cfg['mid_light'],1);ramp.color_ramp.elements.new(.50).color=(*cfg['mid_middle'],1);L.new(mix.outputs['Color'],ramp.inputs[0])
 length=n.new('ShaderNodeValToRGB');length.label='Dark individual root, softly graduated shaft';length.location=(-250,-120);length.color_ramp.elements[0].color=(0,0,0,1);length.color_ramp.elements[-1].color=(1,1,1,1);length.color_ramp.elements.new(.085).color=(.17,.17,.17,1);length.color_ramp.elements.new(.30).color=(.88,.88,.88,1);length.color_ramp.interpolation='EASE';L.new(info.outputs['Intercept'],length.inputs[0])
 finish=n.new('ShaderNodeMixRGB');finish.label='Root to shaft pigment in actual fiber';finish.location=(90,100);finish.inputs[1].default_value=(*cfg['root_color'],1);L.new(length.outputs['Color'],finish.inputs[0]);L.new(ramp.outputs['Color'],finish.inputs[2]);L.new(finish.outputs['Color'],hair.inputs['Color']);L.new(hair.outputs[0],out.inputs['Surface']);mat.diffuse_color=(*cfg['mid_middle'],1)
 d.materials.clear();d.materials.append(mat);return mat.name

def apply_hair_style(scene,prefix,config):
 cfg=json.loads(Path(config).read_text())if isinstance(config,(Path,str))else dict(config)
 if not scene.name.startswith('20 |'):raise ValueError('Only isolated new Scene20 authorized')
 choose(scene);get=lambda name:scene.objects[prefix+' | '+name];o=get(HAIR)
 if len(o.users_scene)!=1 or o.data.users!=1 or o.modifiers or o.parent or o.animation_data:raise ValueError('Protected static native copy required')
 face=Carrier([get(FACE)]);support=Carrier([get(SUPPORT)]);skin=Carrier([get(FACE),get(SUPPORT)]);ob=Carrier([get(i)for i in ROLES]);P,R,N=native(o)
 proposal,cut,tone,front,W=design(P,face,support,cfg);out=proposal.copy();root=[];exit_lost=[];initial=[];final=[];fix=[];attenuated=[];reverted=[];correction=[]
 for i in range(len(P)):
  if i%2500==0:print('D34_LAYERED_CHECK',i,'/',len(P),flush=True)
  sg,d,_,_,_=skin.sign(P[i,0]);root.append(sg*1000)
  if not skin.hit(P[i,0],P[i,1]):exit_lost.append(i)
  a,m=contacts(out[i],R[i],ob)
  if a or m:
   initial.append([i,a,m]);p,ok,move=repair(out[i],R[i],ob,max_shell=.09*W)
   if ok:out[i]=p;fix.append(i);correction.append(move*1000)
   else:
    for strength in (.75,.5,.25,0.):
     trial=cut[i]+strength*(proposal[i]-cut[i]);a,m=contacts(trial,R[i],ob)
     if not(a or m):out[i]=trial;attenuated.append([i,strength]);break
    else:
     # First recover the safely shortened route, not a few original long tails.
     # The strict continuous guard can expose old baseline sub-sample margins.
     p,ok,move=repair(cut[i],R[i],ob,max_shell=.09*W)
     if ok:out[i]=p;fix.append(i);correction.append(move*1000);attenuated.append([i,0.])
     else:
      p,ok,move=repair(P[i],R[i],ob,max_shell=.09*W)
      out[i]=p;reverted.append(i)
      if ok:fix.append(i);correction.append(move*1000)
   a,m=contacts(out[i],R[i],ob)
   if a or m:final.append([i,a,m])
 assert np.array_equal(P[:,:2],out[:,:2]);assert len(root)==len(P)
 # Root pre-attachment stays byte-exact. No loose or buried roots allowed.
 floating=[i for i,v in enumerate(root)if v>.10];buried=[i for i,v in enumerate(root)if v<-1.];
 decision='STATIC_PASS' if not(final or floating or buried or exit_lost)and len(reverted)<=.005*len(P)else 'HOLD'
 curve_len=lambda p:np.linalg.norm(np.diff(p,axis=1),axis=2).sum(axis=1)*1000
 rec={'decision':decision,'curves':len(P),'points':int(P.size//3),'carrier_mesh_hashes':ob.marks,'input_position_sha256':sha(P),'new_position_sha256':sha(out),'root_sha256':sha(P[:,0]),'first_exit_sha256':sha(P[:,:2]),'radius_sha256':sha(R),'length_count_sha256':sha(N),'tone_sha256':sha(tone),'root_exact':True,'first_exit_exact':True,'root_signed_mm':stats(root),'floating_count':len(floating),'buried_count':len(buried),'missing_first_exit_count':len(exit_lost),'pre_repair_strands':len(initial),'pre_repair_examples':initial[:12],'local_corrected_count':len(fix),'max_local_corrected_mm':max(correction,default=0),'attenuated_count':len(attenuated),'reverted_count':len(reverted),'reverted_examples':reverted[:20],'final_bad_count':len(final),'final_bad_examples':final[:30],'axis_contacts':sum(len(v[1])for v in final),'under_radius_or_uncertain_contacts':sum(len(v[2])for v in final),'tip_z_mm':{'old':stats(P[:,-1,2]*1000),'new':stats(out[:,-1,2]*1000),'new_front':stats(out[front>.65,-1,2]*1000),'new_rear':stats(out[front<.35,-1,2]*1000)},'length_mm':{'old':stats(curve_len(P)),'new':stats(curve_len(out))},'changed_controls':int(np.count_nonzero(np.any(P!=out,axis=2))),'style':'Coherent section sweep, native resampled layered lengths, varying turned tips, no re-root, no painted scalp. Exact first 2 controls and radii; actual physical segment axes and adaptive Lipschitz max-radius conservative clearance on all distal piecewise native segments. No certified evaluated interpolation/dynamic fiber-surface proof.'}
 print('D34_STYLE',decision,'initial',len(initial),'repaired',len(fix),'attenuated',len(attenuated),'reverted',len(reverted),'final',len(final),'float',len(floating),'lost',len(exit_lost),flush=True)
 if decision!='STATIC_PASS':return rec
 o.data.attributes['position'].data.foreach_set('vector',out.ravel());o.data.update_tag();rec['material']=material(o,tone,prefix,cfg);o['style_contract']='Static layered actual Curves; original root and first exit + attachment attributes preserved; no dynamic guarantee.';return rec
