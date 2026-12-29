"""Reproject evaluated Blender triangles and measure contour along frozen outward image normals.
Scores only supplied trace points and marks out-of-frame/absent crossings missing, never substitutes zero.
"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_dilation,binary_erosion
parser=argparse.ArgumentParser()
parser.add_argument('--calibration',type=Path,required=True)
parser.add_argument('--variants',type=Path,nargs='+',required=True)
parser.add_argument('--out',type=Path,required=True)
a=parser.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
cal=json.loads(a.calibration.read_text()); variants={v.stem:np.load(v) for v in a.variants};S=3
def project(P,cam):
 W,H=cam['width'],cam['height'];world=np.linalg.inv(cam['matrix_world']);xyz=P@world[:3,:3].T+world[:3,3]
 F=cam['lens_mm']/36*W
 return np.array([W/2-cam['shift_x']*W,H/2+cam['shift_y']*W])+F*xyz[:,:2]*[1,-1]/(-xyz[:,2,None])
def mask(c,g):
 ss=Image.new('L',(c['width']*S,c['height']*S));d=ImageDraw.Draw(ss)
 for k in ('face','support'):
  v=project(g[k],c)
  for tx in g[k+'_tris']:d.polygon([tuple(np.rint(q*S).astype(int)) for q in v[tx]],fill=255)
 return ss
def until(mask,t):
 pt=np.array(t['xy']); n=np.array(t['normal_out']);search=np.linspace(-140,140,841)
 ids=np.rint((pt+search[:,None]*n)*S).astype(int);ix,iy=ids.T
 ok=(ix>=0)&(iy>=0)&(ix<mask.shape[1])&(iy<mask.shape[0])
 target=np.zeros(len(ix),bool);target[ok]=mask[iy[ok],ix[ok]]
 roots=np.where(ok[:-1]&ok[1:]&target[:-1]&~target[1:])[0]
 if len(roots)==0:return None
 root=min(roots,key=lambda i:abs(search[i]));return round(float((search[root]+search[root+1])*.5),4)
compiled={}
for k,m in cal.items():
 compiled[k]={'source':m['source'],'trace':m['trace'],'hypotheses':{}}
 for eq,h in m['hypotheses'].items():
  c=h['camera'];ids=[row['vid'] for row in h['held_from_fit']]; held=np.array([row['xy'] for row in h['held_from_fit']])
  allmetrics={}
  for n,V in variants.items():
   out=mask(c,V)
   if eq=='38':
    reduced=out.resize((c['width'],c['height']),Image.Resampling.LANCZOS)
    reduced.save(a.out/(k+'_'+n+'-mask.png'))
   maska=np.asarray(out)>127
   losses=[until(maska,t) for t in m['trace']]
   finite=np.asarray([x for x in losses if x is not None])
   pr=project(V['face'][ids],c); d=np.linalg.norm(pr-held,axis=1)
   rec=dict(signed_normal_px=losses,count=len(finite),median_signed_px=float(np.median(finite)) if len(finite) else None,median_abs_px=float(np.median(abs(finite))) if len(finite) else None,max_abs_px=float(max(abs(finite))) if len(finite) else None,held_ids=ids,held_point_errors_px=d.tolist())
   allmetrics[n]=rec
  compiled[k]['hypotheses'][eq]=allmetrics
  print(k,eq,[(n,v['count'],v['median_signed_px'],v['median_abs_px'],v['max_abs_px'],v['signed_normal_px']) for n,v in allmetrics.items()])
(a.out/'frozen-scores.json').write_text(json.dumps(compiled,indent=2))
