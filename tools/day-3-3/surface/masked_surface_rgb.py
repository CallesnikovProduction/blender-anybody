"""Measure actual display-coded RGB on fixed model-only geometric masks.
Not calibrated reflectance/radiance/likeness, no source pixel sampling.
"""
from pathlib import Path
import argparse,hashlib,json,numpy as np
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('--masks',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--renders',type=Path,nargs='+',required=True)
a=p.parse_args();j=json.loads((a.masks/'summary.json').read_text());result={'scope':__doc__,'model_masks':j,'rows':{}}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for m in sorted(a.masks.glob('*.npz')):
 take=m.stem;M=np.load(m)['mask'];row={};finger=None
 for dir in a.renders:
  f=dir/(take+'.png');meta=dir/(take+'.camera.json')
  if not f.exists() or not meta.exists():continue
  q=json.loads(meta.read_text());fp=q['fingerprint_sha256'];finger=fp if finger is None else finger;assert fp==finger
  I=np.asarray(Image.open(f).convert('RGB'),float);assert I.shape[:2]==M.shape
  Y=I@np.array([.2126,.7152,.0722]);data={'image_sha':sha(f),'fingerprint':fp,'zones':{}}
  for i,name in enumerate(j['names']):
   if i==0:continue
   g=M==i;d=j['step']
   # Core when neighboring samples have same label; thin bands use all samples.
   core=g.copy()
   for dy,dx in ((-d,0),(d,0),(0,-d),(0,d)):core &=np.roll(g,(dy,dx),(0,1))
   v={}
   for t,k in [('all',g),('core',core)]:
    z=I[k];y=Y[k]
    if len(z):
     v[t]={'n':len(z),'RGB_median':np.median(z,axis=0).round(2).tolist(),'RminusG_median':round(float(np.median(z[:,0]-z[:,1])),2),'Y_p10_50_90_99':np.percentile(y,[10,50,90,99]).round(2).tolist()}
    else:v[t]={'n':0}
   data['zones'][name]=v
  row[dir.name]=data
 result['rows'][take]=row
a.out.write_text(json.dumps(result,indent=2)+'\n')
