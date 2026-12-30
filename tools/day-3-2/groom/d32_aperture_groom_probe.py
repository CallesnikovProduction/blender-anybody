"""Model-only geometric eye aperture and independent scalp/lash/brow projection.
Use explicit frozen input, scene, prefix and fixed camera directions. Transparent
cornea excluded from straight-ray opaque first hits; not refractive/optical or
continuous swept-volume proof. No reference photos or inferred human dimensions.
"""
from __future__ import annotations
import argparse,hashlib,json,math,struct,sys,zlib
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

NAMES=('FaceFit and folded lid margins','Cranial vault and cervical support','External pinna R','External pinna L','Bust underside closure')
EYES=('Scleral volume','Iris diaphragm','Pupil baffle')
SHADES={0:(27,30,35),1:(125,103,85),2:(155,160,169),3:(57,112,155),4:(22,40,61),5:(172,74,75),6:(217,171,73),7:(95,165,127),8:(207,91,141)}

def sha(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def choose(scene):
 bpy.context.window.scene=scene
 if 'Daylight | dressed study' in scene.view_layers:bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study']
 bpy.context.view_layer.update()
def mesh(o):
 ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=ev.to_mesh();m.calc_loop_triangles();v=np.asarray([tuple(ev.matrix_world@x.co)for x in m.vertices],dtype='<f8');f=np.asarray([tuple(x.vertices)for x in m.loop_triangles],dtype='<i4');ev.to_mesh_clear();return v,f
class Tree:
 def __init__(self,entries):
  vertices=[];triangles=[];self.labels=[]
  for label,v,t in entries:
   triangles.extend(tuple(int(i+len(vertices))for i in row)for row in t);vertices.extend(tuple(x)for x in v);self.labels.extend([label]*len(t))
  self.bvh=BVHTree.FromPolygons(vertices,triangles,all_triangles=True);self.v=np.asarray(vertices)
 def cast(self,o,d):
  p,_,i,_=self.bvh.ray_cast(o,d,1.0)
  return (None,0) if p is None else (p,self.labels[i])
def strand_arrays(o):
 d=o.data;c=np.array([len(x.points)for x in d.curves],dtype='<i4');assert len(c)>0 and np.all(c==c[0]);P=np.empty((len(d.points),3),dtype='<f4');r=np.empty(len(P),dtype='<f4');d.attributes['position'].data.foreach_get('vector',P.ravel());d.attributes['radius'].data.foreach_get('value',r);assert all(abs(float(o.matrix_world[i][j])-float(i==j))<1e-7 for i in range(4)for j in range(4));return P.reshape(-1,int(c[0]),3),r.reshape(-1,int(c[0]))
def frame(az,el):
 a,e=map(math.radians,(az,el));d=np.array([math.sin(a)*math.cos(e),-math.cos(a)*math.cos(e),math.sin(e)]);r=np.array([math.cos(a),math.sin(a),0]);u=np.cross(d,r);return np.array([r,u,d]).T

def grid_for(eye_v,B,step,margin):
 q=eye_v@B;lo=q[:,:2].min(0)-margin;hi=q[:,:2].max(0)+margin;lo=np.floor(lo/step)*step;hi=np.ceil(hi/step)*step;n=np.rint((hi-lo)/step).astype(int)+1;return {'origin_xy':lo.tolist(),'step':step,'nx':int(n[0]),'ny':int(n[1])}
def coverage(layer,B,g,raw_depth,vis_depth,raw_mask,vis_mask):
 P,R=layer;glo=np.asarray(g['origin_xy']);s=g['step'];W,H=g['nx'],g['ny'];A=P[:,:-1].reshape(-1,3)@B;Z=P[:,1:].reshape(-1,3)@B;rad=np.maximum(R[:,:-1],R[:,1:]).ravel();A[:,:2]=(A[:,:2]-glo)/s;Z[:,:2]=(Z[:,:2]-glo)/s;rp=rad/s;D=Z-A
 valid=(np.max(np.c_[A[:,0],Z[:,0]],axis=1)+rp>=0)&(np.min(np.c_[A[:,0],Z[:,0]],axis=1)-rp<W)&(np.max(np.c_[A[:,1],Z[:,1]],axis=1)+rp>=0)&(np.min(np.c_[A[:,1],Z[:,1]],axis=1)-rp<H)
 ids=np.flatnonzero(valid);raw=np.zeros(H*W,bool);vis=np.zeros(H*W,bool)
 for k in range(0,len(ids),4000):
  i=ids[k:k+4000];U=A[i];V=D[i];r=rp[i];L=np.linalg.norm(V[:,:2],axis=1);cnt=np.maximum(2,np.ceil(L/.34).astype(int)+1);j=np.arange(cnt.max())[None,:];rows,cols=np.where(j<cnt[:,None]);tt=cols/(cnt[rows]-1);xy=U[rows,:2]+V[rows,:2]*tt[:,None];N=max(1,int(math.ceil(float(r.max()))) if len(r) else 1)
  base=np.rint(xy).astype(int)
  for dx in range(-N,N+1):
   for dy in range(-N,N+1):
    I,J=base[:,0]+dx,base[:,1]+dy;inside=(I>=0)&(I<W)&(J>=0)&(J<H);I,J,ro=I[inside],J[inside],rows[inside];on=raw_mask[J,I]|vis_mask[J,I];I,J,ro=I[on],J[on],ro[on];p=np.column_stack((I,J));a=U[ro,:2];v=V[ro,:2];t=np.clip(np.sum((p-a)*v,axis=1)/np.maximum(np.sum(v*v,axis=1),1e-16),0,1);near=a+t[:,None]*v;dist=np.linalg.norm(p-near,axis=1);hit=dist<=r[ro];dep=U[ro,2]+t*V[ro,2]+s*np.sqrt(np.maximum(r[ro]*r[ro]-dist*dist,0));h0=hit&raw_mask[J,I]&(dep>raw_depth[J,I]+1e-8);h1=hit&vis_mask[J,I]&(dep>vis_depth[J,I]+1e-8);raw[J[h0]*W+I[h0]]=True;vis[J[h1]*W+I[h1]]=True
 return raw.reshape(H,W),vis.reshape(H,W),int(len(ids))

def png(path,rgb):
 H,W,_=rgb.shape
 def c(k,v):return struct.pack('>I',len(v))+k+v+struct.pack('>I',zlib.crc32(k+v)&0xffffffff)
 data=b''.join(b'\x00'+row.tobytes()for row in rgb[::-1]);path.write_bytes(b'\x89PNG\r\n\x1a\n'+c(b'IHDR',struct.pack('>IIBBBBB',W,H,8,2,0,0,0))+c(b'IDAT',zlib.compress(data))+c(b'IEND',b''))
def count(mask):return int(np.count_nonzero(mask))
def metric(covered,mask):
 n=count(mask);k=count(covered&mask);return {'covered':k,'eligible':n,'fraction':k/n if n else None}

def run(scene,prefix,out,views,step,prior_grid=None):
 choose(scene);get=lambda n:scene.objects[prefix+' | '+n];entries=[];eye={};marks={}
 for n in NAMES:
  v,t=mesh(get(n));entries.append((1,v,t));marks[n]=sha(v.tobytes()+t.tobytes())
 for side in 'RL':
  ey=[]
  for j,n in enumerate(EYES,2):
   label=j+(0 if side=='R' else 10);v,t=mesh(get(n+' '+side));ey.append((label,v,t));entries.append((label,v,t));marks[n+' '+side]=sha(v.tobytes()+t.tobytes())
  eye[side]=Tree(ey)
 opaque=Tree(entries);groom={n:strand_arrays(get(n+' • strand groom'))for n in ('Scalp','Lashes','Brows')}
 result={'scene':scene.name,'prefix':prefix,'carrier_mesh_hashes':marks,'groom':{n:{'positions_sha256':sha(P),'radii_sha256':sha(r),'curves':len(P),'points':int(P.size//3)}for n,(P,r)in groom.items()},'views':{},'method':'Opaque straight ray first-hit: eye-only target surfaces vs face/support/pinna/closure plus both opaque eyes; cornea excluded because refractive. Orthographic fixed projected grid; actual native polyline max-endpoint radii, nearest screen distance and approximate front capsule depth; separate scalp/lash/brow cover eligibility before and after lid/opaque occlusion. No photo values, no exact spline/opacity/optical ray transport proof.'}
 for az,el in views:
  B=frame(az,el);view=f'{az:+d}_el{el:+d}';result['views'][view]={};r,u,d=B.T;D=Vector(-d);front=float((opaque.v@d).max()+.05)
  for side in 'RL':
   g=(prior_grid['views'][view][side]['grid'] if prior_grid else grid_for(eye[side].v,B,step,.0025));lo=np.asarray(g['origin_xy']);s=g['step'];W,H=g['nx'],g['ny'];q=eye[side].v@B;clipped=bool(np.any(q[:,:2].min(0)<lo)or np.any(q[:,:2].max(0)>lo+s*np.array([W-1,H-1])));assert not clipped, 'Fixed comparison grid too small for candidate eye volume'
   raw=np.zeros((H,W),np.int16);actual=np.zeros_like(raw);raw_depth=np.full((H,W),-np.inf);vis_depth=np.full_like(raw_depth,-np.inf)
   target_codes=np.arange(2,5)+(0 if side=='R' else 10);base=Vector(d*front)
   for j in range(H):
    row=base+Vector(u*(lo[1]+j*s))
    for i in range(W):
     org=row+Vector(r*(lo[0]+i*s));p,l=eye[side].cast(org,D)
     if p is None:continue
     raw[j,i]=l;raw_depth[j,i]=float(p.dot(Vector(d)));p2,l2=opaque.cast(org,D);actual[j,i]=l2
     if p2 is not None:vis_depth[j,i]=float(p2.dot(Vector(d)))
   raw_mask=np.isin(raw,target_codes);vis_mask=np.isin(actual,target_codes);raw_ip=np.isin(raw,target_codes[1:]);vis_ip=np.isin(actual,target_codes[1:]);vis_p=actual==target_codes[2];vis_i=actual==target_codes[1];vis_s=actual==target_codes[0]
   cov={};masks={}
   for n,layer in groom.items():
    U,V,N=coverage(layer,B,g,raw_depth,vis_depth,raw_mask,vis_mask);masks[n]=V;row_n=vis_mask.sum(axis=1);rr=(V&vis_mask).sum(axis=1);rows=row_n>=20
    cov[n]={'projection_candidate_segments':N,'eye_only_iris_pupil_overlap':metric(U,raw_ip),'visible_aperture_overlap':metric(V,vis_mask),'visible_iris_pupil_overlap':metric(V,vis_ip),'visible_iris_overlap':metric(V,vis_i),'visible_pupil_overlap':metric(V,vis_p),'max_row_covered_fraction_when_at_least_20_aperture_samples':float(np.max(rr[rows]/row_n[rows])) if rows.any()else None}
   anyg=np.logical_or.reduce(list(masks.values()));stats={'grid':g,'eye_only_first_hits':{n:count(raw==l)for n,l in zip(EYES,target_codes)},'actual_visible_first_hits':{n:count(actual==l)for n,l in zip(EYES,target_codes)},'eye_only_iris_pupil':count(raw_ip),'visible_iris_pupil':count(vis_ip),'iris_pupil_blocked_by_skin':count(raw_ip&(actual==1)),'iris_pupil_blocked_by_other_opaque':count(raw_ip&~vis_ip&(actual!=1)),'visible_aperture':count(vis_mask),'eye_only_aperture':count(raw_mask),'hair_free_visible_iris_pupil':count(vis_ip&~anyg),'groom_union_visible_iris_pupil':metric(anyg,vis_ip),'groom_union_visible_aperture':metric(anyg,vis_mask),'layers':cov};result['views'][view][side]=stats
   rgb=np.zeros((H,W,3),np.uint8);rgb[:]=SHADES[0];rgb[(raw_mask)&(~vis_mask)]=SHADES[1];rgb[vis_s]=SHADES[2];rgb[vis_i]=SHADES[3];rgb[vis_p]=SHADES[4];rgb[masks['Lashes']&vis_mask]=SHADES[5];rgb[masks['Scalp']&vis_mask]=SHADES[6];rgb[masks['Brows']&vis_mask]=SHADES[7];png(out/(view+'_'+side+'_aperture.png'),rgb)
   print('APERTURE',view,side,'visible',stats['visible_aperture'],'ip',stats['visible_iris_pupil'],'pupil',count(vis_p),'lash aperture',cov['Lashes']['visible_aperture_overlap'],'lash ip',cov['Lashes']['visible_iris_pupil_overlap'],'scalp ip',cov['Scalp']['visible_iris_pupil_overlap'],flush=True)
 return result

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene-index',type=int,required=True);p.add_argument('--prefix',required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--grid-from',type=Path);p.add_argument('--fixture',type=Path);p.add_argument('--step-mm',type=float,default=.12);p.add_argument('--views',nargs='*',default=['0,0','-35,0','35,0','-63,0','72,1']);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);h=hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest();assert h==a.expected_sha;a.out.mkdir(parents=True,exist_ok=False);sc,=[x for x in bpy.data.scenes if x.name.startswith(f'{a.scene_index:02d} |')];views=[tuple(map(int,v.split(',')))for v in a.views];r=run(sc,a.prefix,a.out,views,a.step_mm*.001,json.load(open(a.grid_from)) if a.grid_from else None);r['source_sha256']=h;r['grid_from_sha256']=hashlib.sha256(a.grid_from.read_bytes()).hexdigest()if a.grid_from else None;(a.out/'aperture.json').write_text(json.dumps(r,ensure_ascii=False,indent=2));print('D32_APERTURE_COMPLETE',flush=True)
