"""Measure native RGB codes on exact sampled analytic geometry masks.
No face/reference pixels; not calibrated radiometry, true ray AOV or clinical colour.
Pass sidecar and frozen raster guard; separate narrow path classes incl failed rays.
"""
from pathlib import Path
import argparse,json,hashlib,sys,itertools
import numpy as np
from PIL import Image
p=argparse.ArgumentParser()
p.add_argument('--maps',type=Path,required=True);p.add_argument('--renders',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(y,x,code):
    if not len(code):return {'n':0}
    return {'n':len(code),'center_xy':[round(float(np.mean(x)),2),round(float(np.mean(y)),2)],
    'bbox_xy':[int(x.min()),int(y.min()),int(x.max()),int(y.max())],'display_Y_p10_50_90':[round(float(q),2) for q in np.percentile(code,[10,50,90])],
    'display_Y_mean':round(float(code.mean()),2),'fraction_display_Y_ge210':round(float(np.mean(code>=210)),5)}
j=json.loads((a.maps/'summary.json').read_text());names=j['class_names']
classes=('sclera','after_back_iris','after_back_pupil','before_back_sclera','after_back_sclera','TIR_back','no_back','nonfront','iris','pupil')
group={'iris':('iris',),'pupil':('pupil',),'sclera':('sclera',),'through_iris':('after_back_iris',),'through_pupil':('after_back_pupil',),'over_before_back':('before_back_sclera',),'over_after_back':('after_back_sclera',),'optical_missing':('no_back','nonfront','TIR_back','TIR_front')}
layers=['first','bypass','straight','Snell']
result={'source_sha':j['source_sha'],'preset_sha':j['preset_sha'],'step':j['step'],'scope':'Y709 weighted non-linear display RGB codes after common frozen OCIO transform, not true radiance. Sample geometry endpoints from one direct Snell path and actual image colors at same pixel centers. Bright codes may combine reflection/refraction/fills/SSS, not per-component energy. Eroded core requires same class & side at all four nearest stride neighbors. Coordinates are model render only; no gaze inference from source pixels.','rows':{}}
for f in sorted(a.renders.glob('*.camera.json')):
    meta=json.loads(f.read_text());mode=meta['camera_mode']
    if mode not in j['rows'] or meta['material_pass']!='native':continue
    assert meta['preset_file_sha256']==j['preset_sha'];png=f.with_name(f.name.removesuffix('.camera.json')+'.png')
    if not png.exists():continue
    z=np.load(a.maps/(mode+'.npz'));M=z['class_maps'];sides=z['eye_side']
    rgb=np.asarray(Image.open(png).convert('RGB'),float)
    assert M.shape[1:]==rgb.shape[:2]==(meta['height'],meta['width'])
    Y=rgb@np.array([.2126,.7152,.0722]);d=j['step']; mp=M[3]
    row={'camera_mode':mode,'light':meta['lighting_mode'],'camera_fingerprint_sha256':meta['fingerprint_sha256'],'render_sha':sha(png),'sidecar_sha':sha(f),'per_side':{}}
    for sid,code in [('R',1),('L',2)]:
        v={};sm=sides==code
        for name,cats in group.items():
            flag=np.isin(mp,[names.index(t) for t in cats])&sm
            y,x=np.where(flag);core=flag.copy()
            for dy,dx in ((-d,0),(d,0),(0,-d),(0,d)):core &= np.roll(flag,(dy,dx),(0,1))
            yc,xc=np.where(core)
            v[name]={'all':stats(y,x,Y[y,x]),'core':stats(yc,xc,Y[yc,xc])}
        for n,l in enumerate(layers):
            v['geometric_'+l]={}
            for cats,name in [(('iris','after_back_iris','before_back_iris'),'iris'),(('pupil','after_back_pupil','before_back_pupil'),'pupil'),(('sclera','after_back_sclera','before_back_sclera'),'sclera')]:
                flag=np.isin(M[n],[names.index(t) for t in cats])&sm;y,x=np.where(flag)
                v['geometric_'+l][name]={k:w for k,w in stats(y,x,Y[y,x]).items() if k in ('n','center_xy','bbox_xy')}
        for left,right,key in [('through_iris','sclera','iris_sclera_core_delta'),('through_pupil','through_iris','pupil_iris_core_delta')]:
            ls,rs=v[left]['core'],v[right]['core']
            if ls['n']>=6 and rs['n']>=6:v[key]=round(ls['display_Y_p10_50_90'][1]-rs['display_Y_p10_50_90'][1],2)
        row['per_side'][sid]=v
    result['rows'][png.stem]=row
# Separate moving-key perturbation on same static eye geometry, not automatically gloss energy.
for mode,rows in itertools.groupby(sorted(result['rows'].items(),key=lambda p:p[1]['camera_mode']),key=lambda p:p[1]['camera_mode']):
    pairs=dict((r['light'],n) for n,r in rows)
    if not {'window_left','window_right'}<=set(pairs):continue
    a0,a1=(pairs[x] for x in ('window_left','window_right'))
    i0,i1=(np.asarray(Image.open(a.renders/(n+'.png')).convert('RGB'),float)@np.array([.2126,.7152,.0722]) for n in (a0,a1))
    q=np.load(a.maps/(mode+'.npz'));M=q['class_maps'];S=q['eye_side']
    for sid,code in [('R',1),('L',2)]:
        mask=(M[0]==names.index('outer_cornea'))&(S==code)
        y,x=np.where(mask)
        if len(y)<8:continue
        c=(i0[y,x],i1[y,x]);delta=c[1]-c[0]
        def weighted_centroid(w):
            if np.sum(w)<=0:return None
            return [round(float(np.average(x,weights=w)),3),round(float(np.average(y,weights=w)),3)]
        eyes={}
        for t,vals in zip(('left','right'),c):
            lim=np.percentile(vals,90);eyes[t]={'p90_display_Y':round(float(lim),2),'weighted_topdecile_xy':weighted_centroid(np.maximum(vals-lim,0))}
        result.setdefault('key_changes',{}).setdefault(mode,{})[sid]={'samples':len(x),'mean_abs_delta_Y':round(float(np.mean(abs(delta))),2),'brighter_with_right_xy':weighted_centroid(np.maximum(delta,0)),'brighter_with_left_xy':weighted_centroid(np.maximum(-delta,0)),**eyes}
a.out.write_text(json.dumps(result,indent=2)+'\n')
