"""Editable static brow/lash art from actual model carrier and private style config.
No photos, camera-derived personal coordinates, liner, skin or optical edits.
Public API apply_groom(scene, prefix, config): exclusive isolated target scene,
replace only its two existing native curve datablocks; leave scalp/history intact.
Store stable evaluated face triangle/barycentric attachment and root inset for
future transfer. Regenerate on final frozen carrier using same style config.
"""
from __future__ import annotations
import math,random,json,hashlib
from collections import Counter
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def digest(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def qstat(a):return dict(zip(('min','p05','p50','p95','max'),map(float,np.quantile(a,[0,.05,.5,.95,1])))) if len(a) else {}
def smooth(t):t=max(0.,min(1.,t));return t*t*(3-2*t)
def profile(c,x):return float(np.interp(x,[k[0]for k in c],[k[1]for k in c]))
class Surface:
 def __init__(self,objects):
  verts=[];faces=[];self.components={}
  for o in objects:
   ob=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=ob.to_mesh();m.calc_loop_triangles();V=np.array([tuple(ob.matrix_world@x.co)for x in m.vertices],dtype='<f8');T=np.array([tuple(t.vertices)for t in m.loop_triangles],dtype='<i4');ob.to_mesh_clear();self.components[o.name]=digest(V.tobytes()+T.tobytes());faces.extend(tuple(int(i+len(verts))for i in t)for t in T);verts.extend(tuple(v)for v in V)
  self.V=np.array(verts);self.T=np.array(faces,dtype='<i4');self.tree=BVHTree.FromPolygons(verts,faces,all_triangles=True);self.lo=self.V.min(0);self.hi=self.V.max(0)
 def ray(self,x,z):
  p,n,i,d=self.tree.ray_cast(Vector((float(x),-.55,float(z))),Vector((0,1,0)),1.)
  return None if p is None else (p,n if n.y<=0 else -n,i,d)
 def nearest(self,p):return self.tree.find_nearest(Vector(p))
 def axis(self,a,b):
  a,b=Vector(a),Vector(b);d=b-a;return d.length>1e-10 and self.tree.ray_cast(a,d.normalized(),d.length)[0] is not None
 def margin(self,a,b,r):
  a,b=Vector(a),Vector(b);return min(self.tree.find_nearest(a.lerp(b,t))[3]for t in (0.,.125,.25,.375,.5,.625,.75,.875,1.))-r
 def attachment(self,p,n,idx,inset):
  t=self.V[self.T[idx]];v=np.asarray(p)-t[0];ab=t[1]-t[0];ac=t[2]-t[0];d00=ab@ab;d01=ab@ac;d11=ac@ac;d20=v@ab;d21=v@ac;den=d00*d11-d01*d01;assert abs(den)>1e-20;y=(d11*d20-d01*d21)/den;z=(d00*d21-d01*d20)/den
  return int(idx),(float(1-y-z),float(y),float(z)),float(inset)

def eye_names(prefix,side,transparent=True):
 roles=('Scleral volume','Iris diaphragm','Pupil baffle')+ (('Corneal shell',) if transparent else ())
 return [prefix+' | '+n+' '+side for n in roles]

def aperture(face,opaque,sclera):
 """Model's actual x/z projected upper/lower skin boundary, no photo fit."""
 lo,hi=sclera.lo,sclera.hi;zs=np.linspace(lo[2],hi[2],105);dxs=np.linspace(lo[0],hi[0],181)
 def visible(x,z):
  a=face.ray(x,z);b=opaque.ray(x,z);return b is not None and (a is None or b[3]<a[3]-.000015)
 valid=[]
 for x in dxs:
  zz=[k for k,z in enumerate(zs)if visible(x,z)]
  if len(zz)<3 or min(zz)==0 or max(zz)==len(zs)-1:continue
  q0,q1=zs[min(zz)-1],zs[min(zz)];p0,p1=zs[max(zz)],zs[max(zz)+1]
  for _ in range(9):
   mid=(q0+q1)/2
   if visible(x,mid):q1=mid
   else:q0=mid
   mid=(p0+p1)/2
   if visible(x,mid):p0=mid
   else:p1=mid
  valid.append([x,q0,p1])
 if len(valid)<20:raise RuntimeError('No suitable visible lid aperture')
 a=np.array(valid);sgn=1 if (lo[0]+hi[0])>0 else -1;inner=a[0,0]if sgn>0 else a[-1,0];outer=a[-1,0]if sgn>0 else a[0,0]
 return {'x':a[:,0],'lower':a[:,1],'upper':a[:,2],'inner':float(inner),'outer':float(outer),'width':abs(outer-inner),'upper_peak':float(a[:,2].max()),'sgn':sgn}

def root_on_face(face,eye,edge,x,direction,W,r,separation,row):
 for off in (.006,.010,.014,.019,.025,.033):
  z=edge+direction*W*(off+row*.004);p=face.ray(x,z);e=eye.ray(x,z)
  if p is None or (e is not None and e[3]<=p[3]+.000015):continue
  if eye.nearest(p[0])[3]<max(3*r,separation*2+.00012):continue
  return p
 return None

def seat_distal(face,P,R,safe,max_shift=.00048):
 # Local normal-only correction of initial arch where a polyline chord skims skin.
 # Root stays fixed; all edits bounded and later independently checked.
 original=[p.copy() for p in P];q=[p.copy()for p in P]
 for _ in range(3):
  changed=False
  for j in range(1,len(q)):
   p,n,_,d=face.nearest(q[j]);n=n if n.y<=0 else -n;sign=(q[j]-p).dot(n);goal=max(R[max(0,j-1):min(len(R),j+2)])+safe+.000055
   if sign<goal:
    q[j]=p+n*goal;changed=True
  for j in range(1,len(q)-1):
   rad=max(R[j],R[j+1]);v=q[j+1]-q[j];worst=None
   for t in (0.,.125,.25,.375,.5,.625,.75,.875,1.):
    m=q[j]+v*t;p,n,_,d=face.nearest(m);n=n if n.y<=0 else -n;sg=(m-p).dot(n)
    if worst is None or sg<worst[0]:worst=(sg,n)
   if face.axis(q[j],q[j+1])or worst[0]<rad+safe:
    shift=max(.000035,rad+safe+.000055-worst[0]);q[j]+=worst[1]*shift;q[j+1]+=worst[1]*shift;changed=True
  if not changed:break
 if max((a-b).length for a,b in zip(original,q))>max_shift:return P
 return q

def physical(face,eyes,P,R,safe):
 # First root exit intentionally crosses skin; all later axes/margins independent.
 if not face.axis(P[0],P[1]):return 'missing_exit',0.,0.
 sm=1.;em=1.
 for j,(a,b)in enumerate(zip(P,P[1:])):
  rad=max(R[j],R[j+1]);e=eyes.margin(a,b,rad);em=min(em,e)
  if eyes.axis(a,b)or e<safe:return 'optic_contact',sm,em
  if j:
   s=face.margin(a,b,rad);sm=min(sm,s)
   if face.axis(a,b)or s<safe:return 'skin_contact',sm,em
 return None,sm,em

def entry_points(p,n,inset,r,safe,flow):
 base=p-n*inset;first=p+n*(r+safe+.00009)+flow
 return [base,first]

def lash_path(face,eyes,hit,L,fan,direction,rad,rise,curl,safe,n=16):
 p,no,idx,_=hit;inset=.000085;P=entry_points(p,no,inset,rad,safe,Vector((fan*.018,-L*.032,direction*L*.010)));R=[rad*(1-.94*(k/(n-1))**2.0)for k in range(n)]
 for k in range(2,n):
  u=k/(n-1);forward=(.96*u-.55*u*u)*(1+.13*curl);up=(.12*u+.88*u*u)*rise*(1-.10*curl);xx=fan*(.27*u+.73*u*u)
  q=p+Vector((xx,-L*forward,direction*L*up));q+=no*(.00006*math.sin(math.pi*u))
  a=face.ray(q.x,q.z);b=eyes.ray(q.x,q.z);fore=[h[0].y for h in (a,b)if h is not None]
  if fore:q.y=min(q.y,min(fore)-max(R[k]+safe+.00009,.00016))
  P.append(q)
 P=seat_distal(face,P,R,safe)
 issue,sm,em=physical(face,eyes,P,R,safe)
 if issue:return None,issue
 return (P,R,face.attachment(p,no,idx,inset),sm,em),None

def build_lashes(face,eyes,aps,cfg):
 paths=[];radii=[];attach=[];meta=[];reject=Counter();safe=cfg['radius_safety_mm']*.001
 for side,a in aps.items():
  W=a['width'];sgn=a['sgn'];rng=random.Random(cfg['seed']+101+(0 if side=='R'else 1))
  for band,direction in (('upper',1),('lower',-1)):
   nG=cfg[band+'_groups'];sizes=cfg[band+'_bundle_sizes'];lprof=cfg[band+'_length_profile'];fprof=cfg[band+'_fan_profile'];rg=cfg[band+'_radius_mm'];kept_groups=Counter();counts=Counter();lens=[];margins=[];lo,hi=0.065,0.935
   for g in range(nG):
    t0=lo+(hi-lo)*(g+.5+rng.uniform(-.16,.16))/nG;N=rng.choice(sizes);gL=W*profile(lprof,t0)*rng.uniform(.89,1.12);gFan=sgn*W*profile(fprof,t0)+sgn*W*rng.uniform(-.007,.007);gCurl=rng.uniform(-1,1)
    for k in range(N):
     counts['requested']+=1;member=(k-(N-1)/2)/max(1,N-1);t=max(.025,min(.975,t0+member*(hi-lo)/nG*.56+rng.uniform(-.0014,.0014)));x=a['inner']+(a['outer']-a['inner'])*t;edge=float(np.interp(x,a['x'],a[band]));core=(band=='upper' and 'upper_core_radius_mm' in cfg and (k==N//2 or (N>=4 and k==(N-1)//2)));rad=.001*rng.uniform(*(cfg['upper_core_radius_mm'] if core else rg))*(1-(.13 if t<.16 else 0));L=gL*((1.07 if core else .87)+rng.uniform(-.10,.10));fan=gFan+sgn*W*(member*(.010 if band=='upper' else .019)+rng.uniform(-.003,.003));hit=root_on_face(face,eyes,edge,x,direction,W,rad,safe,k%2)
     if hit is None:reject[f'{side}_{band}_root']+=1;continue
     # One conservative path adjustment if needed; never change attachment to conceal contact.
     art,err=lash_path(face,eyes,hit,L,fan,direction,rad,cfg[band+'_rise'],gCurl+rng.uniform(-.25,.25),safe)
     if art is None:
      art,err=lash_path(face,eyes,hit,L*.91,fan*.88,direction,rad,cfg[band+'_rise']*.94,gCurl,safe)
      if art is not None:counts['bounded_shortened']+=1
     if art is None:reject[f'{side}_{band}_{err}']+=1;continue
     P,R,A,sm,em=art;paths.append(P);radii.append(R);attach.append(A);meta.append((0 if side=='R'else 1,1 if band=='upper'else 2,g,t));counts['accepted']+=1;kept_groups[g]+=1;lens.append(sum((b-a).length for a,b in zip(P,P[1:]))*1000);margins.append(em*1000)
   print('LASH',side,band,dict(counts),'groups',len(kept_groups),'length mm',qstat(lens),'min eye margin mm',min(margins)if margins else None,flush=True)
   if counts['accepted']<.90*counts['requested']or len(kept_groups)<nG*.9:raise RuntimeError(f'Lash density gate failed {side} {band} {dict(counts)}; rejected {dict(reject)}')
 return paths,radii,attach,meta,{'rejected':dict(reject)}

def brow_path(face,eyes,hit,x,z,sgn,length,angle,rad,safe,loft,n=12):
 p,norm,idx,_=hit;inset=.000075;flow=Vector((sgn*length*math.cos(angle)*.015,0,length*math.sin(angle)*.015));P=entry_points(p,norm,inset,rad,safe,flow);R=[rad*(1-.91*(k/(n-1))**1.5)for k in range(n)]
 for k in range(2,n):
  u=k/(n-1);# gentle comb bend, no random point jitter
  xx=x+sgn*length*math.cos(angle)*u;zz=z+length*(math.sin(angle)*u-.10*u*u);h=face.ray(xx,zz)
  if h is None:return None,'surface_ray'
  q,no,_,_=h;lift=rad+safe+.00009+loft*math.sin(math.pi*u)**.80;P.append(q+no*lift)
 P=seat_distal(face,P,R,safe)
 issue,sm,em=physical(face,eyes,P,R,safe)
 if issue:return None,issue
 return (P,R,face.attachment(p,norm,idx,inset),sm,em),None

def build_brows(face,eyes,aps,cfg):
 paths=[];radii=[];attach=[];meta=[];reject=Counter();safe=cfg['radius_safety_mm']*.001
 for side,a in aps.items():
  W=a['width'];sgn=a['sgn'];rng=random.Random(cfg['seed']+301+(0 if side=='R'else 1));inner=a['inner']-sgn*W*cfg['brow_inner_extension'];outer=a['outer']+sgn*W*cfg['brow_outer_extension'];N=cfg['brows_per_side'];ts=np.linspace(0,1,301);weights=np.array([profile(cfg['brow_halfwidth_profile'],t)*(cfg.get('brow_medial_density',.35)+(1-cfg.get('brow_medial_density',.35))*smooth(t/cfg.get('brow_medial_ramp',.14)))*(1-.48*smooth((t-.72)/.28)) for t in ts]);cdf=np.cumsum(weights);cdf/=cdf[-1];counts=Counter();lens=[];margins=[]
  for i in range(N):
   t=float(np.interp((i+rng.random())/N,cdf,ts));x=inner+(outer-inner)*t;v=(rng.random()+rng.random()-1)if rng.random()<.78 else rng.uniform(-1,1);z=a['upper_peak']+W*(profile(cfg['brow_center_profile'],t)+v*profile(cfg['brow_halfwidth_profile'],t));h=face.ray(x,z);counts['requested']+=1
   if h is None:reject[side+'_root']+=1;continue
   rad=.001*rng.uniform(*cfg['brow_radius_mm'])*(.76+.24*smooth(t/.17))*(1-.20*smooth((t-.73)/.27));length=W*profile(cfg['brow_length_profile'],t)*rng.uniform(.76,1.24)
   # Medial up; lower body sweeps upwards; upper body sweeps toward central comb; tail drops.
   medial=(1-smooth(t/.26))*1.12;body=(.32-.55*v)*(smooth(t/.21))*(1-smooth((t-.60)/.40));tail=-.42*smooth((t-.61)/.39);angle=max(-.62,min(1.34,medial+body+tail+rng.uniform(-.13,.13)));loft=rng.uniform(.00009,.00025)
   art,err=brow_path(face,eyes,h,x,z,sgn,length,angle,rad,safe,loft)
   if art is None:
    art,err=brow_path(face,eyes,h,x,z,sgn,length*.87,angle,rad,safe,loft+.00009)
    if art is not None:counts['bounded_shortened']+=1
   if art is None:reject[f'{side}_{err}']+=1;continue
   P,R,A,sm,em=art;paths.append(P);radii.append(R);attach.append(A);meta.append((0 if side=='R'else 1,3,-1,t));counts['accepted']+=1;lens.append(sum((b-a).length for a,b in zip(P,P[1:]))*1000);margins.append(sm*1000)
  print('BROW',side,dict(counts),'length mm',qstat(lens),'min distal skin margin mm',min(margins)if margins else None,flush=True)
  if counts['accepted']<.9*N:raise RuntimeError(f'Brow density gate failed {side} {dict(counts)}, rejects {dict(reject)}')
 return paths,radii,attach,meta,{'rejected':dict(reject)}

def material(prefix,kind,cfg):
 m=bpy.data.materials.new(f'{prefix} | {kind.title()} sculpted fibers');m.diffuse_color=(*cfg[kind+'_color_light'],1);m.use_nodes=True;nt=m.node_tree;nt.nodes.clear();out=nt.nodes.new('ShaderNodeOutputMaterial');hair=nt.nodes.new('ShaderNodeBsdfHairPrincipled');hair.parametrization='COLOR';info=nt.nodes.new('ShaderNodeHairInfo');ramp=nt.nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=(*cfg[kind+'_color_dark'],1);ramp.color_ramp.elements[1].color=(*cfg[kind+'_color_light'],1);nt.links.new(info.outputs['Random'],ramp.inputs[0]);nt.links.new(ramp.outputs['Color'],hair.inputs['Color']);nt.links.new(hair.outputs[0],out.inputs['Surface'])
 for name,value in [('Roughness',cfg.get(kind+'_roughness',.48)),('Radial Roughness',cfg.get(kind+'_radial_roughness',.53)),('Coat',.025)]:
  if name in hair.inputs:hair.inputs[name].default_value=value
 return m

def replace(o,P,R,A,meta,mat,face_mark):
 if o.type!='CURVES'or len(o.users_scene)!=1 or o.data.users!=1:raise ValueError('Target native groom must be exclusive to isolated scene')
 d=bpy.data.hair_curves.new(o.name+' · D33 editable fibers');d.add_curves([len(x)for x in P]);V=np.asarray([tuple(q)for x in P for q in x],dtype='<f4');r=np.asarray([x for row in R for x in row],dtype='<f4');d.attributes['position'].data.foreach_set('vector',V.ravel());ra=d.attributes.get('radius')or d.attributes.new('radius','FLOAT','POINT');ra.data.foreach_set('value',r)
 def attr(name,typ,arr,field='value'):
  q=d.attributes.new(name,typ,'CURVE');q.data.foreach_set(field,np.asarray(arr).ravel())
 attr('d33_attach_triangle','INT',[x[0]for x in A]);attr('d33_attach_bary','FLOAT_VECTOR',[x[1]for x in A],'vector');attr('d33_attach_inset','FLOAT',[x[2]for x in A]);attr('d33_side','INT',[x[0]for x in meta]);attr('d33_region','INT',[x[1]for x in meta]);attr('d33_group','INT',[x[2]for x in meta]);attr('d33_along','FLOAT',[x[3]for x in meta]);d.materials.append(mat);old=o.data;o.data=d;o['attachment_contract']='Evaluated face triangle/barycentric + inset. Editable static Curves; regenerate on frozen carrier if mesh changes.';o['attachment_face_sha256']=face_mark
 # Keep the existing collection and view-layer switches; old exclusive duplicated data is no longer needed.
 if old.users==0:bpy.data.hair_curves.remove(old)
 return {'curves':len(P),'points':len(V),'position_sha256':digest(V),'radius_sha256':digest(r),'root_sha256':digest(np.asarray([x[0]for x in P],dtype='<f4')),'radius_mm':qstat(r*1000),'face_signature':face_mark,'attachment_attrs': ['d33_attach_triangle','d33_attach_bary','d33_attach_inset'],'region_counts':dict(Counter(str(x[0])+':'+str(x[1])for x in meta))}

def apply_groom(scene,prefix='D33',config=None):
 if not scene.name.startswith('19 |'):raise ValueError('Only isolated Scene19 grooming candidate authorized')
 if config is None:raise ValueError('Explicit style config required')
 cfg=json.loads(Path(config).read_text())if isinstance(config,(str,Path))else dict(config)
 bpy.context.window.scene=scene
 if 'Daylight | dressed study' in scene.view_layers:bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study']
 bpy.context.view_layer.update();get=lambda n:scene.objects[prefix+' | '+n];fo=get('FaceFit and folded lid margins');face=Surface([fo]);eyes=Surface([scene.objects[n]for s in 'RL'for n in eye_names(prefix,s)]);aps={s:aperture(face,Surface([scene.objects[n]for n in eye_names(prefix,s,False)]),Surface([get('Scleral volume '+s)]))for s in 'RL'};mark=list(face.components.values())[0]
 L=build_lashes(face,eyes,aps,cfg);B=build_brows(face,eyes,aps,cfg);out={'face':mark,'aperture_width_mm':{s:a['width']*1000 for s,a in aps.items()},'style_config_digest':hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),'scope':'Actual native Curves, no new liner; full per-strand 9-point sample margins vs actual skin/eye in generation.'}
 for label,kind,x in [('Lashes','lash',L),('Brows','brow',B)]:
  P,R,A,meta,qa=x;out[label]=replace(get(label+' • strand groom'),P,R,A,meta,material(prefix,kind,cfg),mark)|qa
 return out
