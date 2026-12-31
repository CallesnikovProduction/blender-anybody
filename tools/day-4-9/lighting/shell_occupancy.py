"""Model-only orthographic first-surface occupancy of explicitly selected mesh roles.

This is a deterministic pixel-center triangle intersection/raster diagnostic. It
does not render BRDF, glints, refraction, shadows, or the eye's perceived color.
A true transparent optic's first surface is still a geometric first surface, not
its final visible iris. A native opaque-pigment attribute contract is optional
and reported separately. Uses external role selectors and frozen cameras only.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from scipy.ndimage import label

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def camera_from_mode(preset,mode):
    o=preset['modes'][mode]; assert o.get('projection',preset['camera']['projection'])=='ORTHO'
    az,el=np.deg2rad([o['az'],o['el']])
    z=np.array([np.sin(az)*np.cos(el),-np.cos(az)*np.cos(el),np.sin(el)])
    x=np.cross([0.,0.,1.],z); x/=np.linalg.norm(x); y=np.cross(z,x)
    distance=o.get('distance',preset['camera']['distance'])
    t=np.array([o['x'],*o.get('target_yz',preset['focal_target_yz'])])
    mat=np.eye(4);mat[:3,:3]=np.column_stack((x,y,z));mat[:3,3]=t+z*distance
    return {'camera_mode':mode,'camera_matrix_world':mat.tolist(),'span':o['span'],
            'width':o['size'][0],'height':o['size'][1],
            'camera_settings':{**preset['camera'],'projection':'ORTHO','distance':distance}}

def verify_actual_camera(calculated,actual,tolerance=2e-6):
    for k in ('camera_mode','span','width','height'):
        if calculated[k]!=actual[k]:raise ValueError('Camera fixture differs at '+k)
    x,y=calculated['camera_settings'],actual['camera_settings']
    for k in ('projection','clip_start','clip_end','distance','dof'):
        if x[k]!=y[k]:raise ValueError('Camera fixture differs at '+k)
    if np.max(np.abs(np.asarray(calculated['camera_matrix_world'])-np.asarray(actual['camera_matrix_world'])))>tolerance:
        raise ValueError('Actual evaluated camera differs from frozen pose')

def buffers(W,H):
    return {'depth':np.full(W*H,np.inf),'role':np.zeros(W*H,np.uint16),
            'eye':np.zeros(W*H,np.uint16),'pigment':np.zeros(W*H,np.uint8)}

def mesh(native,spec):
    P=np.asarray(native[spec['points']],float);T=np.asarray(native[spec['triangles']],int)
    assert P.ndim==2 and P.shape[1]==3 and T.ndim==2 and T.shape[1]==3 and np.isfinite(P).all()
    assert T.size and T.min()>=0 and T.max()<len(P)
    if 'active_materials' in spec:
        mi=np.asarray(native[spec['material_indices']]);assert len(mi)==len(T)
        T=T[np.isin(mi,spec['active_materials'])]
    a=None
    if 'attributes' in spec:
        r=spec['attributes']
        a=np.column_stack([native[r[k]] for k in ('coordinate','iris_radius','pupil_radius','anterior')])
        assert a.shape==(len(P),6) and np.isfinite(a).all();assert (a[:,3]>a[:,4]).all()
    return P,T,a

def raster(p,t,attributes,camera,buff,role,eye):
    W,H=camera['width'],camera['height'];span=float(camera['span']);m=np.asarray(camera['camera_matrix_world'])
    q=(p-m[:3,3])@m[:3,:3];dz=-q[:,2];u=np.c_[W*.5-.5+q[:,0]*W/span,H*.5-.5-q[:,1]*W/span]
    U=u[t];Z=dz[t]; near=camera['camera_settings']['clip_start']; far=camera['camera_settings']['clip_end']
    mn=np.maximum(np.ceil(U.min(1)).astype(int),0);mx=np.minimum(np.floor(U.max(1)).astype(int),[W-1,H-1])
    dims=np.maximum(mx-mn+1,0);count=dims.prod(1)
    # Typical portrait fixtures enclose all geometry in depth. Reject a crossing
    # instead of silently ignoring a clipped triangle.
    if np.any((count>0)&(Z.min(1)<near)&(Z.max(1)>near)) or np.any((count>0)&(Z.min(1)<far)&(Z.max(1)>far)):
        raise ValueError('Geometry crosses camera clipping plane; not supported')
    indices=np.flatnonzero((count>0)&(Z.min(1)>=near)&(Z.max(1)<=far))
    for start in range(0,len(indices),512):
        ii=indices[start:start+512];n=count[ii];k=np.repeat(ii,n)
        r=np.arange(len(k))-np.repeat(np.cumsum(n)-n,n)
        px=mn[k,0]+r%dims[k,0];py=mn[k,1]+r//dims[k,0]
        u=U[k];e1=u[:,1]-u[:,0];e2=u[:,2]-u[:,0];delta=np.column_stack((px,py))-u[:,0]
        cross=e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0];ok=np.abs(cross)>1e-12
        w1=np.divide(delta[:,0]*e2[:,1]-delta[:,1]*e2[:,0],cross,out=np.zeros(len(k)),where=ok)
        w2=np.divide(e1[:,0]*delta[:,1]-e1[:,1]*delta[:,0],cross,out=np.zeros(len(k)),where=ok)
        b=np.column_stack((1-w1-w2,w1,w2));ok&=(b.min(1)>=-1e-8)
        k=k[ok];b=b[ok];pix=py[ok]*W+px[ok];depth=np.einsum('ij,ij->i',b,Z[k])
        order=np.lexsort((depth,pix));ix=order[np.r_[True,pix[order][1:]!=pix[order][:-1]]] if len(order) else order
        # Consistent nearest depth plus explicit caller role order for exact ties.
        ix=ix[depth[ix]<buff['depth'][pix[ix]]]
        if not len(ix):continue
        pp=pix[ix];buff['depth'][pp]=depth[ix];buff['role'][pp]=role;buff['eye'][pp]=eye
        if attributes is None:buff['pigment'][pp]=0
        else:
            a=np.einsum('ij,ijk->ik',b[ix],attributes[t[k[ix]]]);r=np.linalg.norm(a[:,:3],axis=1)
            buff['pigment'][pp]=np.where((a[:,5]>=.5)&(r<=a[:,4]),3,np.where((a[:,5]>=.5)&(r<=a[:,3]),2,1))

def bbox(mask):
    y,x=np.where(mask)
    return None if not len(x) else [int(x.min()),int(y.min()),int(x.max()),int(y.max())]

def components(mask):
    ids=label(mask)[0]
    return sorted(np.bincount(ids.ravel())[1:].tolist(),reverse=True)

def summarize(camera,buf,eye_only,roles,sections=None):
    W,H=camera['width'],camera['height'];reshape=lambda x:x.reshape(H,W)
    output={}
    names={int(r['role_id']):r['id'] for r in roles};category={int(r['role_id']):r['physical_class'] for r in roles}
    for i,only in eye_only.items():
        eye=reshape(buf['eye'])==i;rid=reshape(buf['role']);pig=reshape(buf['pigment'])
        alone=reshape(only['eye'])==i;aloner=reshape(only['role']);alonep=reshape(only['pigment'])
        per_role={}
        for q in sorted(names):
            ro=eye&(rid==q);same_alone=alone&(aloner==q)
            if np.any(ro) or np.any(same_alone):
                per_role[names[q]]={'physical_class':category[q],'visible_n':int(ro.sum()),'eye_only_n':int(same_alone.sum()),
                    'unclassified_n':int((ro&(pig==0)).sum()),'scleral_pigment_class_n':int((ro&(pig==1)).sum()),
                    'iris_pigment_class_n':int((ro&(pig==2)).sum()),'pupil_pigment_class_n':int((ro&(pig==3)).sum())}
        pigment=eye&(pig>=2);alone_pig=alone&(alonep>=2);b=bbox(eye)
        # Row coordinates frozen from a baseline report on subsequent comparisons.
        rows=(sections or {}).get(str(i))
        if rows is None:rows=[] if b is None else sorted(set(int(round(b[1]+f*(b[3]-b[1]))) for f in (.25,.5,.75)))
        outrows=[]
        for yy in rows:
            assert 0<=yy<H
            e=eye[yy];xs=np.flatnonzero(e);rr={}
            for q in sorted(names):
                n=int(np.sum(e&(rid[yy]==q)))
                if n: rr[names[q]]=n
            outrows.append({'y':yy,'visible_n':int(e.sum()),'x_min':None if not len(xs) else int(xs.min()),'x_max':None if not len(xs) else int(xs.max()),
                            'physical_roles':rr,'iris_pigment_n':int(np.sum(e&(pig[yy]==2))),
                            'pupil_pigment_n':int(np.sum(e&(pig[yy]==3)))})
        output[str(i)]={'direct_visible_n':int(eye.sum()),'eye_only_n':int(alone.sum()),
                         'direct_visible_pigment_n':int(pigment.sum()),'eye_only_pigment_n':int(alone_pig.sum()),
                         'visible_bbox':b,'visible_components':components(eye),
                         'pigment_components':components(pigment),'rows':outrows,'roles':per_role}
    return output

def evaluate(native,camera,roles,sections=None):
    W,H=camera['width'],camera['height'];buf=buffers(W,H)
    eye_only={i:buffers(W,H) for i in sorted({int(r.get('eye_id',0)) for r in roles}-{0})}
    assert len({int(r['role_id']) for r in roles})==len(roles)
    for spec in roles:
        P,T,a=mesh(native,spec);r=int(spec['role_id']);i=int(spec.get('eye_id',0));assert r>0
        raster(P,T,a,camera,buf,r,i)
        if i:raster(P,T,a,camera,eye_only[i],r,i)
    return summarize(camera,buf,eye_only,roles,sections),buf

def main():
    p=argparse.ArgumentParser()
    for k in ('native','config','fixture','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--actual-sidecars',type=Path);p.add_argument('--baseline-report',type=Path)
    p.add_argument('--masks',type=Path);a=p.parse_args()
    cfg=json.loads(a.config.read_text());f=json.loads(a.fixture.read_text());n=np.load(a.native,allow_pickle=False)
    base=json.loads(a.baseline_report.read_text()) if a.baseline_report else None
    if base and base['fixture_sha256']!=sha(a.fixture):raise ValueError('Baseline fixture SHA differs')
    modes=[];names=set()
    for c in cfg['cameras']:
        cam=camera_from_mode(f,c['mode']); assert c['id'] not in names; names.add(c['id'])
        actual=False
        if a.actual_sidecars and c.get('take'):
            ap=a.actual_sidecars/(c['take']+'.camera.json')
            if ap.exists():
                side=json.loads(ap.read_text());verify_actual_camera(cam,side);actual=True
        modes.append((c,cam,actual))
    results={};masks={}
    for c,cam,actual in modes:
        sections=None
        if base:
            ref=base['cameras'][c['id']]['eyes'];sections={i:[r['y'] for r in v['rows']] for i,v in ref.items()}
        eyes,b=evaluate(n,cam,cfg['roles'],sections)
        results[c['id']]={'camera_mode':c['mode'],'actual_sidecar_checked':actual,'eyes':eyes}
        for k in ('eye','role','pigment'):masks[c['id']+'__'+k]=b[k].reshape(cam['height'],cam['width'])
    out={'schema':'physical-eye-occupancy-v1','native_sha256':sha(a.native),'fixture_sha256':sha(a.fixture),'config_sha256':sha(a.config),
         'camera_geometry':'Frozen analytic orthographic pose used identically for all pixel-center tests; actual evaluated renderer sidecar checked to tolerance where provided but not substituted. No optical/radiance/light inference.',
         'classification':'Explicit visible mesh class and optional opaque native pigment fields. Eye-only is a counterfactual geometric silhouette, not the rendered eye. Pixel centers, no AA, no lashes or transparent transmission.',
         'cameras':results}
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    if a.masks:np.savez_compressed(a.masks,**masks)

if __name__=='__main__':main()
