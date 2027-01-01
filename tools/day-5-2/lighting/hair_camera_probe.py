"""Model-only fixed camera projection of visible hair centerline/cell envelope.
The conservative sampled cell mask is not an opacity/radiance/contact metric.
Actual matched Blender renders decide appearance. No reference image input.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from scipy.ndimage import label

def digest(x): return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def camera(p, mode):
    o=p["modes"][mode]; W,H=o["size"]; proj=o.get("projection",p["camera"]["projection"])
    if "camera_matrix_world" in o:
        M=np.asarray(o["camera_matrix_world"],float)
    else:
        az,el=np.deg2rad([o["az"],o["el"]])
        z=np.array([np.sin(az)*np.cos(el),-np.cos(az)*np.cos(el),np.sin(el)])
        x=np.cross([0.,0.,1.],z);x/=np.linalg.norm(x);y=np.cross(z,x)
        M=np.eye(4);M[:3,:3]=np.column_stack((x,y,z))
        t=np.array([o["x"],*o.get("target_yz",p["focal_target_yz"])])
        M[:3,3]=t+z*o.get("distance",p["camera"]["distance"])
    return W,H,proj,M,o

def project(P,C):
    W,H,pr,M,o=C
    q=(P-M[:3,3])@M[:3,:3];z=-q[...,2]
    if np.any(z<=0):raise ValueError("points behind camera")
    if pr=="ORTHO":
        s=W/o["span"];u=np.stack((W/2-.5+q[...,0]*s,H/2-.5-q[...,1]*s),axis=-1)
        rad=np.full(z.shape,s)
    elif pr=="PERSP":
        f,cx,cy=o["intrinsics_px"];rad=f/z
        u=np.stack((cx-.5+q[...,0]*rad,cy-.5-q[...,1]*rad),axis=-1)
    else:raise ValueError(pr)
    return u,z,rad

def mesh_depth(P,T,C,depth,owner,world_z,role):
    W,H,pr,*_=C
    U,Z,_=project(P,C);u=U[T];z=Z[T];wz=P[T,2];mn=np.maximum(np.ceil(u.min(1)).astype(int),0);mx=np.minimum(np.floor(u.max(1)).astype(int),[W-1,H-1])
    dims=np.maximum(mx-mn+1,0);cnt=dims.prod(1);ids=np.flatnonzero(cnt>0)
    for k in range(0,len(ids),512):
        ii=ids[k:k+512];nn=cnt[ii];t=np.repeat(ii,nn);d=np.arange(len(t))-np.repeat(np.cumsum(nn)-nn,nn)
        x=mn[t,0]+d%dims[t,0];y=mn[t,1]+d//dims[t,0]
        a=u[t];e1=a[:,1]-a[:,0];e2=a[:,2]-a[:,0];r=np.c_[x,y]-a[:,0]
        cross=e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0];ok=np.abs(cross)>1e-12
        b1=np.divide(r[:,0]*e2[:,1]-r[:,1]*e2[:,0],cross,out=np.zeros(len(t)),where=ok)
        b2=np.divide(e1[:,0]*r[:,1]-e1[:,1]*r[:,0],cross,out=np.zeros(len(t)),where=ok)
        b=np.c_[1-b1-b2,b1,b2];ok&=(b.min(1)>=-1e-8);b=b[ok];t=t[ok];pix=y[ok]*W+x[ok]
        if pr=="PERSP":
            b=b/z[t];D=1/b.sum(1);b*=D[:,None]
        else:D=np.einsum("ij,ij->i",b,z[t])
        zw=np.einsum("ij,ij->i",b,wz[t]);order=np.lexsort((D,pix));ix=order[np.r_[True,pix[order][1:]!=pix[order][:-1]]] if len(order) else order
        ix=ix[D[ix]<depth[pix[ix]]];j=pix[ix];depth[j]=D[ix];owner[j]=role;world_z[j]=zw[ix]

def hair_depth(P,R,C):
    W,H,pr,*_=C;U,Z,scale=project(P,C)
    if P.ndim!=3 or R.shape!=P.shape[:2]: raise ValueError("curve/radius shape")
    V=P.shape[1]-1;n=len(P)
    depth=np.full(W*H,np.inf);winner=np.full(W*H,-1,np.int32)
    # A sample spacing of <=0.45 pixel in screen space, plus conservative
    # cell hit when centerline/radius reaches the cell circumdisk. Not opacity.
    for first in range(0,n,512):
        last=min(n,first+512)
        u0=U[first:last,:-1].reshape(-1,2);u1=U[first:last,1:].reshape(-1,2)
        z0=Z[first:last,:-1].ravel();z1=Z[first:last,1:].ravel()
        r0=(R[first:last,:-1]*scale[first:last,:-1]).ravel()
        r1=(R[first:last,1:]*scale[first:last,1:]).ravel()
        radius_max=float(max(r0.max(),r1.max())); cap=int(np.ceil(radius_max+.71))
        counts=np.maximum(2,np.ceil(np.linalg.norm(u1-u0,axis=1)/.45).astype(int)+1)
        seg=np.repeat(np.arange(len(u0)),counts);j=np.arange(len(seg))-np.repeat(np.cumsum(counts)-counts,counts)
        t=j/(counts[seg]-1);a=u0[seg]+(u1[seg]-u0[seg])*t[:,None]
        if pr=="PERSP":d=1/((1-t)/z0[seg]+t/z1[seg])
        else:d=(1-t)*z0[seg]+t*z1[seg]
        radius=(1-t)*r0[seg]+t*r1[seg]
        d=d-radius/(scale[first:last,:-1].ravel()[seg]+1e-12)
        ids=seg//V+first
        cp=np.rint(a).astype(int)
        for dy in range(-cap,cap+1):
            for dx in range(-cap,cap+1):
                ij=cp+[dx,dy];ok=(ij[:,0]>=0)&(ij[:,0]<W)&(ij[:,1]>=0)&(ij[:,1]<H)&(np.linalg.norm(ij-a,axis=1)<=radius+.71)
                pix=ij[ok,1]*W+ij[ok,0];dd=d[ok];cc=ids[ok]
                order=np.lexsort((dd,pix));ix=order[np.r_[True,pix[order][1:]!=pix[order][:-1]]] if len(order) else order
                ix=ix[dd[ix]<depth[pix[ix]]];q=pix[ix];depth[q]=dd[ix];winner[q]=cc[ix]
    return depth,winner

def masks(data,C):
    W,H,*_=C;dep=np.full(W*H,np.inf);role=np.zeros(W*H,np.uint8);wz=np.zeros(W*H);role_names=sorted(k[:-3] for k in data.files if k.endswith("__P") and k[:-3]+"__T" in data.files)
    face=[k for k in role_names if k.startswith("FaceFit")]
    if len(face)!=1:raise ValueError("explicit face mesh required")
    rn=[face[0]]+[k for k in role_names if k!=face[0]]
    for i,k in enumerate(rn,1):
        mesh_depth(data[k+"__P"],data[k+"__T"],C,dep,role,wz,i)
    hd,win=hair_depth(data["P"],data["R"],C)
    visible=np.isfinite(hd)&(hd<dep);win[~visible]=-1;face_hit=role==1
    eye_hit=np.isin(role,[i for i,k in enumerate(rn,1) if k.startswith("Ocular")])
    outer=visible&(role==0);over=visible&face_hit;over_eye=visible&eye_hit
    # Model-defined face height bands, not subject measurements.
    FP=data[face[0]+"__P"];zmax=FP[:,2].max();zmin=FP[:,2].min();upper=face_hit&(wz>=zmax-(zmax-zmin)*.18)
    return {k:v.reshape(H,W) for k,v in {"visible":visible,"outer":outer,"over_face":over,"over_eye":over_eye,"face":face_hit,"upper":upper,"over_upper":visible&upper,"eye":eye_hit,"winner":win}.items()}

def report(m):
    def bounds(a):
        y,x=np.where(a);return None if not len(x) else [int(x.min()),int(y.min()),int(x.max()),int(y.max())]
    return {k:{"cells":int(m[k].sum()),"bbox":bounds(m[k])} for k in ("visible","outer","over_face","over_eye","upper","over_upper","eye")}|{"visible_curve_ids":int(len(np.unique(m["winner"][m["winner"]>=0])))}
def main():
    a=argparse.ArgumentParser();a.add_argument("--base",required=True);a.add_argument("--candidate");a.add_argument("--fixture",required=True);a.add_argument("--modes",nargs="+",required=True);a.add_argument("--out",required=True);a.add_argument("--masks");x=a.parse_args()
    p=json.load(open(x.fixture));b=np.load(x.base);c=np.load(x.candidate) if x.candidate else None
    out={"schema":"hair-camera-cell-envelope-v1","fixture_sha256":digest(x.fixture),"base_sha256":digest(x.base),"candidate_sha256":digest(x.candidate) if c else None,"limitations":"Conservative subpixel sampled centerline-cell projection, diameter from model radii. No optical opacity, BRDF, clipping contacts, actual skin or reference silhouette claim. Full physical face and active eye exterior meshes are retained; lashes and brows omitted so hair-only occlusion measurable.","modes":{}};arrays={}
    for name in x.modes:
        C=camera(p,name);bm=masks(b,C);r={"base":report(bm)}
        for k,v in bm.items():arrays[f"{name}__base__{k}"]=v
        if c is not None:
            cm=masks(c,C);r["candidate"]=report(cm);r["changed_cells"]={k:{"lost":int(np.sum(bm[k]&~cm[k])),"new":int(np.sum(cm[k]&~bm[k]))} for k in ("visible","outer","over_face","over_eye","over_upper")}
            for k,v in cm.items():arrays[f"{name}__candidate__{k}"]=v
        out["modes"][name]=r;print(name,r,flush=True)
    Path(x.out).write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
    if x.masks:np.savez_compressed(x.masks,**arrays)
if __name__=="__main__":main()
