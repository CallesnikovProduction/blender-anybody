"""Projected scalp-only coverage on actually visible skin triangles, model-only.
Uses explicit orthographic fixed camera fixture. Piecewise native control segments,
max endpoint projected radii; not a Cycles hair material/opacity measurement.
"""
import bpy,sys,json,math,hashlib,argparse,struct,zlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from d31_root_interface import Mesh,arrays,choose_layer

def png(path,rgb):
 def chunk(k,v):return struct.pack('>I',len(v))+k+v+struct.pack('>I',zlib.crc32(k+v)&0xffffffff)
 H,W,_=rgb.shape;data=b''.join(b'\x00'+row.tobytes()for row in rgb);path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',W,H,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(data))+chunk(b'IEND',b''))
def basis(az,el):
 a,e=map(math.radians,(az,el));d=np.array([math.sin(a)*math.cos(e),-math.cos(a)*math.cos(e),math.sin(e)]);r=np.array([math.cos(a),math.sin(a),0.]);up=np.cross(d,r);return np.array([r,up,d]).T

def raster_triangles(mesh,project,zbuf,owner,world_z,label):
 V=project(mesh.V);H,W=zbuf.shape
 for ii in mesh.T:
  t=V[ii];xmin=max(0,int(math.ceil(t[:,0].min())));xmax=min(W-1,int(math.floor(t[:,0].max())));ymin=max(0,int(math.ceil(t[:,1].min())));ymax=min(H-1,int(math.floor(t[:,1].max())))
  if xmin>xmax or ymin>ymax:continue
  a,b,c=t;M=np.array([(b-a)[:2],(c-a)[:2]]).T;det=np.linalg.det(M)
  if abs(det)<1e-12:continue
  Y,X=np.mgrid[ymin:ymax+1,xmin:xmax+1];q=np.stack((X-a[0],Y-a[1]),axis=-1)@np.linalg.inv(M).T;u,v=q[:,:,0],q[:,:,1];w=1-u-v
  dep=a[2]+u*(b[2]-a[2])+v*(c[2]-a[2]);target=zbuf[ymin:ymax+1,xmin:xmax+1];win=(u>=-1e-8)&(v>=-1e-8)&(w>=-1e-8)&(dep>target)
  target[win]=dep[win];owner[ymin:ymax+1,xmin:xmax+1][win]=label;Z=mesh.V[ii,2];world_z[ymin:ymax+1,xmin:xmax+1][win]=(Z[0]+u*(Z[1]-Z[0])+v*(Z[2]-Z[0]))[win]

def coverage(Q,R,project,pix_per_world,zbuf,owner):
 A=project(Q[:,:-1].reshape(-1,3));B=project(Q[:,1:].reshape(-1,3));rr=np.maximum(R[:,:-1],R[:,1:]).ravel()*pix_per_world;H,W=zbuf.shape;ans=np.zeros(H*W,bool);delta=B-A
 valid=(np.maximum(A[:,0],B[:,0])+rr>=0)&(np.minimum(A[:,0],B[:,0])-rr<W)&(np.maximum(A[:,1],B[:,1])+rr>=0)&(np.minimum(A[:,1],B[:,1])-rr<H)
 ids=np.flatnonzero(valid)
 for k in range(0,len(ids),12000):
  i=ids[k:k+12000];U=A[i];D=delta[i];rad=rr[i];L=np.linalg.norm(D[:,:2],axis=1);cnt=np.maximum(2,np.ceil(L/.36).astype(int)+1);s=np.arange(cnt.max())[None,:];ok=s<cnt[:,None];rows,cols=np.where(ok);t=cols/(cnt[rows]-1);xy=U[rows,:2]+D[rows,:2]*t[:,None];I=np.rint(xy[:,0]).astype(int);J=np.rint(xy[:,1]).astype(int);good=(I>=0)&(I<W)&(J>=0)&(J<H);I,J,rows=I[good],J[good],rows[good];on=owner[J,I]!=0;I,J,rows=I[on],J[on],rows[on];q=np.column_stack((I,J));a=U[rows,:2];v=D[rows,:2];tt=np.clip(np.sum((q-a)*v,axis=1)/np.maximum(np.sum(v*v,axis=1),1e-16),0,1);near=a+v*tt[:,None];dist=np.linalg.norm(q-near,axis=1);dep=U[rows,2]+tt*D[rows,2];hit=(dist<=rad[rows])&(dep>zbuf[J,I]+1e-7);ans[J[hit]*W+I[hit]]=True
 return ans.reshape(H,W)

def main(a):
 s,=[s for s in bpy.data.scenes if s.name.startswith(f'{a.scene_index:02d} |')];choose_layer(s);get=lambda n:s.objects[a.prefix+' | '+n];names=('FaceFit and folded lid margins','Cranial vault and cervical support','External pinna R','External pinna L','Bust underside closure');meshes=[Mesh(get(n))for n in names];Q,R,_=arrays(get('Scalp • strand groom'));fixture=json.load(open(a.fixture));res={'scene':s.name,'source_sha':a.expected_sha,'fixture_sha':hashlib.sha256(a.fixture.read_bytes()).hexdigest(),'samples':{},'method':'Orthographic visible triangle depth, piecewise native scalp axis projected max-endpoint-radius coverage, exact pixel-center distance+depth. Discrete ray mask, not alpha/opacity/spline render.'}
 for mode in ('head_front','head_neg35','head_pos35'):
  m=fixture['modes'][mode];assert m['projection']=='ORTHO';W,H=[int(x*a.supersample)for x in m['size']];target=np.array([m['x'],*m.get('target_yz',fixture['focal_target_yz'])]);b=basis(m['az'],m['el']);S=W/m['span']
  def project(v):
   p=(v-target)@b;p[:,0]=p[:,0]*S+(W-1)/2;p[:,1]=-p[:,1]*S+(H-1)/2;return p
  Z=np.full((H,W),-np.inf);owner=np.zeros((H,W),np.uint8);world=np.zeros((H,W));
  for i,o in enumerate(meshes,1):raster_triangles(o,project,Z,owner,world,i)
  occ=coverage(Q,R,project,S,Z,owner);face=owner==1;fz=meshes[0].V[:,2];u=(world-fz.min())/(fz.max()-fz.min());edge=np.zeros_like(face)
  for j in range(H):
   ix=np.flatnonzero(face[j]);
   if len(ix)>1:
    b=max(1,int(.12*(ix[-1]-ix[0]+1)));edge[j,ix[:b]]=True;edge[j,ix[-b:]]=True
  def count(m):
   n=int(m.sum());k=int((m&occ).sum());return {'visible_samples':n,'covered_by_scalp':k,'sample_fraction':k/max(1,n)}
  parts={n:count(owner==i)for i,n in enumerate(names,1)};bands={n:count(face&f)for n,f in [('lower_face_height',u<1/3),('mid_face_height',(u>=1/3)&(u<2/3)),('upper_face_height',u>=2/3)]};edges={n:count(face&edge&f)for n,f in [('lower_outer_band',u<1/3),('mid_outer_band',(u>=1/3)&(u<2/3)),('upper_outer_band',u>=2/3)]}
  res['samples'][mode]={'angle':m['az'],'size':[W,H],'skin':parts,'face_height_bands':bands,'outer_12pct_face_row_bands':edges};rgb=np.zeros((H,W,3),np.uint8);rgb[:]=[36,39,43];rgb[owner==2]=[118,127,137];rgb[owner==1]=[194,200,207];rgb[(owner==3)|(owner==4)]=[224,192,137];rgb[owner==5]=[94,105,115];rgb[occ]=[221,77,75];png(a.out/(mode+'-skin-coverage.png'),rgb);print('OCCLUSION',mode,parts['FaceFit and folded lid margins'],flush=True)
 (a.out/'visibility.json').write_text(json.dumps(res,ensure_ascii=False,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--scene-index',type=int,required=True);p.add_argument('--prefix',required=True);p.add_argument('--fixture',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--supersample',type=int,default=2);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);assert hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest()==a.expected_sha;a.out.mkdir(parents=True,exist_ok=False);main(a)
