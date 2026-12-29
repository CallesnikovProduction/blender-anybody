"""Calibrated comparison; candidate grid is trained only on declared rows in the primary working sequence.
Input is normalized (non-image) private trace/camera JSON. No camera optimization, shape edits or image access here.
Residual is exact projected mesh union intersection along each measured outward trace normal. Positive = model extends past trace. Fixed-row x is saved separately.
Camera columns use Blender world_from_camera and full 3x3 matrix intrinsics (width-independent).
"""
import argparse,json,math,statistics
from pathlib import Path
import numpy as np
from d23_field import delta,validate,MAX_AXIS,MAX_NORM

def prep(geo):
    parts=[geo[k] for k in ('face','support')]
    vv=np.vstack([p['verts'] for p in parts]); first=np.asarray(parts[0]['tris']); second=np.asarray(parts[1]['tris'])+len(parts[0]['verts']); f=np.vstack((first,second))
    ee=np.sort(np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[0,2]])),axis=1); ee=np.unique(ee,axis=0)
    return vv,ee,f

def world_to_image(verts,cam):
    camera_to_world=np.array(cam['matrix_world'],dtype=float);world_to_camera=np.linalg.inv(camera_to_world)
    v=verts@world_to_camera[:3,:3].T+world_to_camera[:3,3]
    assert np.all(v[:,2]<-1e-4),'Camera behind any mesh'
    ray=np.column_stack((-v[:,0]/v[:,2],v[:,1]/v[:,2],np.ones(len(v))))
    result=ray@np.asarray(cam['K']).T
    return result[:,:2]/result[:,2:]

def split_x(verts,ee,cam,rows):
    xy=world_to_image(verts,cam); p,q=xy[ee[:,0]],xy[ee[:,1]]
    res=[]
    for row in rows:
        py=float(row['y'])
        mask=(py>=np.minimum(p[:,1],q[:,1])) & (py<np.maximum(p[:,1],q[:,1]))
        maskid=np.flatnonzero(mask)
        if not len(maskid):res.append((float('nan'),[-1,-1]));continue
        d=(py-p[mask,1])/(q[mask,1]-p[mask,1])
        x=p[mask,0]+d*(q[mask,0]-p[mask,0]);i=(np.argmin(x) if row['side']=='left' else np.argmax(x))
        res.append((float(x[i]),ee[maskid[i]].tolist()))
    return res

def normal_sample(verts,tris,cam,rows):
    xy=world_to_image(verts,cam)
    tr=xy[tris]
    results=[]
    for row in rows:
        center=np.array([row['x'],row['y']]);nn=np.asarray(row['normal_out']);tt=np.array([-nn[1],nn[0]])
        ray=(tr-center)@nn;tangent=(tr-center)@tt
        touched=np.flatnonzero((tangent.min(axis=1)<=0)&(tangent.max(axis=1)>=0))
        seg=[]
        for i in touched:
            it=tangent[i];ir=ray[i];hit=[]
            for j in range(3):
                a=j-1;b=j
                if it[a]==0:hit.append((ir[a],(int(tris[i,a]),int(tris[i,a]))))
                if it[a]*it[b]<0:
                    t=-it[a]/(it[b]-it[a]);hit.append((ir[a]+(ir[b]-ir[a])*t,(int(tris[i,a]),int(tris[i,b]))))
            if len(hit)<2:continue
            hit.sort();seg.append((float(hit[0][0]),float(hit[-1][0]),hit[-1][1]))
        seg.sort()
        merged=[]
        for lo,hi,pair in seg:
            if merged and lo<=merged[-1][1]+1e-6:
                ex=merged[-1]
                if hi>ex[1]:merged[-1]=(ex[0],hi,pair)
            else:merged.append((lo,hi,pair))
        # Select the outward-facing boundary of the visible continuous area nearest to the trace,
        # not interior triangle edges, and do not hop from cheek to detached shoulder on the far ray.
        if not merged:results.append((float('nan'),[-1,-1]));continue
        hit=min(merged,key=lambda s:abs(s[1]));assert math.isfinite(hit[1])
        results.append((hit[1],list(hit[2])))
    return results

def summarize(res):
    rs=[e for e in res if math.isfinite(e)]
    if not rs:return {'n':0}
    return {'n':len(rs),'mean_abs_px':statistics.mean(abs(e) for e in rs),'median_abs_px':statistics.median(abs(e) for e in rs),'median_signed_px':statistics.median(rs),'max_abs_px':max(abs(e) for e in rs)}

def analyze(g,j,out):
    base,be,bf=prep(g['B']);C,ce,cf=prep(g['C']);wx=np.array([delta(v,1,0) for v in base]);wy=np.array([delta(v,0,1) for v in base])
    frozen=j['frames']; fit_views=[s for s in frozen if any(r['set']=='fit' for r in s['rows'])]
    assert fit_views and all(s['role']=='primary' for s in fit_views)
    focus=j['nominal_focus']
    def predict(v,e,p):
        return [(s['id'],lens,s['rows'],normal_sample(v,p,camera,s['rows']),split_x(v,e,camera,s['rows'])) for s in frozen for lens,camera in s['cameras'].items()]
    for frm in frozen:
        for focus_tag, camera in frm['cameras'].items():
            xy=world_to_image(base,camera)
            err=max(np.linalg.norm(xy[a['vid']]-a['projected']) for a in camera['correspondences'])
            assert err<.1, ('operator camera conversion mismatched',frm['id'],focus_tag,err)
    def fit_eval(v):
        # Weight one view equally so adjacent duplicates do not set the result by sheer sampling density.
        xx=[]
        for s in fit_views:
            rows=[r for r in s['rows'] if r['set']=='fit'];pred=normal_sample(v,bf,s['cameras'][focus],rows)
            err=np.array([(x/max(1.,float(row['uncertainty_px']))) for row,(x,e) in zip(rows,pred)])
            if not np.all(np.isfinite(err)):return float('inf')
            q=np.abs(err);h=np.where(q<=1,.5*q*q,q-.5)
            xx.append(float(h.mean()))
        return statistics.mean(xx)
    cfg={'B':(base,be,bf),'C':(C,ce,cf)}
    dgrid=np.arange(-4,4.1,.5)*.001
    def grid(mode):
        trials=[]
        for W in ([0.] if mode=='Y_only' else dgrid):
            for D in ([0.] if mode=='X_only' else dgrid):
                if math.hypot(W,D)>MAX_NORM+1e-10:continue
                v=base+W*wx+D*wy
                trials.append((fit_eval(v),math.hypot(W,D),float(W),float(D)))
        best=min(trials);W,D=best[-2:];cfg[mode]=(base+W*wx+D*wy,be,bf)
        return {'fit_scaled_huber':best[0],'width_m':W,'depth_m':D,'hypotheses':len(trials)}
    params={k:grid(k) for k in ['X_only','Y_only','XY_check']}
    # XY is diagnosis for non-identifiability only; D is the single best axis variant if independently supported.
    rpt={}
    for mode,(v,e,p) in cfg.items():
        rpt[mode]={}
        for id,lens,rows,pred,horiz in predict(v,e,p):
            obs=[]
            for row,(signed,edge),(x,re) in zip(rows,pred,horiz):
                d=None if not math.isfinite(signed) else float(signed)
                obs.append(dict(row,x_pred=None if not math.isfinite(x) else x,signed_px=d,signed_horizontal_model_minus_photo_px=None if not math.isfinite(x) else float(x-row['x']),silhouette_edge_ids=edge,horizontal_edge_ids=re))
            rpt[mode].setdefault(id,{})[lens]={'rows':obs,'parts':{k:summarize([r['signed_px'] for r in obs if r['signed_px'] is not None and r['set']==k]) for k in ['fit','test','secondary']}}
    result={'frozen_input':j.get('frozen_input'),'nominal_focus':focus,'params':params,'nominal_B_scaled_huber':fit_eval(base),'results':rpt}
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(params)
    for mode,frames in rpt.items():
        for id,cases in frames.items():
            lens=cases.get(focus) or next(iter(cases.values()))
            print(mode,id,lens['parts'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('geometry');p.add_argument('frozen');p.add_argument('out');a=p.parse_args()
    analyze(json.loads(Path(a.geometry).read_text()),json.loads(Path(a.frozen).read_text()),Path(a.out))
