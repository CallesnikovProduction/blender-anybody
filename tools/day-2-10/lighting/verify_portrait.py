"""Inspect full-size model-only PNGs, sanitize metadata without changing pixels, check matched takes.
Usage: python verify_portrait.py --preset JSON --output report.json --set Label DIR CLEAN [--set ...] [--takes ...]
"""
import argparse,hashlib,json,struct
from pathlib import Path
from PIL import Image
import numpy as np
def sh(b): return hashlib.sha256(b).hexdigest()
def chunks(path):
 data=path.read_bytes(); i=8; out=[]
 while i<len(data):
  n,t=struct.unpack('>I4s',data[i:i+8]); out.append(t.decode()); i+=12+n
 assert i==len(data)
 return out
def same_key(p,q):
 a={k:v for k,v in p.items() if k not in ('fingerprint_sha256','lighting_mode','lighting')}
 b={k:v for k,v in q.items() if k not in ('fingerprint_sha256','lighting_mode','lighting')}
 return a==b and p['lighting'][1:]==q['lighting'][1:] and all(p['lighting'][0].get(k)==q['lighting'][0].get(k) for k in ('shape','size','size_y','power')) and p['lighting'][0]['matrix']!=q['lighting'][0]['matrix']
def main():
 p=argparse.ArgumentParser();p.add_argument('--preset',required=True,type=Path);p.add_argument('--set',action='append',nargs=3,required=True);p.add_argument('--output',required=True,type=Path);p.add_argument('--takes',nargs='+');a=p.parse_args()
 preset_bytes=a.preset.read_bytes(); spec=json.loads(preset_bytes); lock=sh(preset_bytes); all_ids={x[0]:x for x in spec['takes']}
 takes=a.takes or [i[0] for i in spec['takes']]
 for n in takes:
  if n not in all_ids: raise ValueError(n)
 sets={}; sides={}; records={}
 for label,root,clean in a.set:
  root,clean=Path(root),Path(clean);clean.mkdir(parents=True,exist_ok=True);sets[label]={};sides[label]={}; records[label]={}
  for name in takes:
   stem=root/name; path=stem.with_suffix('.png'); side=stem.with_suffix('.camera.json')
   if not path.exists() or not side.exists():raise ValueError(f'Missing {path} or sidecar')
   data=side.read_bytes(); f=json.loads(data)
   assert f['preset_file_sha256']==lock
   s={k:v for k,v in f.items() if k!='fingerprint_sha256'}
   assert sh(json.dumps(s,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode())==f['fingerprint_sha256']
   render=Image.open(path);render.load()
   assert render.mode=='RGB' and render.size==(f['width'],f['height'])
   pixels=np.asarray(render)
   assert pixels.std()>3 and pixels.max()>15 and np.unique(pixels.reshape(-1,3),axis=0).shape[0]>100
   dst=clean/path.name
   Image.fromarray(pixels).save(dst,format='PNG',compress_level=7)
   sanitized=np.asarray(Image.open(dst))
   assert np.array_equal(pixels,sanitized)
   assert set(chunks(dst))<={'IHDR','IDAT','IEND'}
   records[label][name]={'size':list(render.size),'sidecar_sha256':sh(data),'pixel_sha256':sh(pixels.tobytes()),'clean_png_sha256':sh(dst.read_bytes()),'mode':f['material_pass'],'std_rgb':float(pixels.std()),'minmax_rgb':[int(pixels.min()),int(pixels.max())]}
   sides[label][name]=data;sets[label][name]=f
 pairs=[]
 labs=list(sets)
 for name in takes:
  for i,A in enumerate(labs):
   for B in labs[i+1:]:
    assert sides[A][name]==sides[B][name],f'mismatched camera/light/preset: {A} {B} {name}'
    pairs.append({'A':A,'B':B,'take':name,'exact_bytes_equal':True})
 key_pairs=[]
 for label,S in sets.items():
  for n,m in [('01_pos72_window_left','05_pos72_window_right'),('02_neg63_window_left','06_neg63_window_right'),('03_eyes_front_window_left','04_eyes_front_window_right')]:
   if n in S and m in S:
    assert same_key(S[n],S[m])
    key_pairs.append({'set':label,'takes':[n,m],'only_rectangular_window_pose_moves':True})
 a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps({'preset_sha256':lock,'sets':records,'paired_sidecar_checks':pairs,'relight_checks':key_pairs},indent=2)+'\n')
 print(len(takes)*len(labs),'valid frames,',len(pairs),'matched byte-identical sidecars,',len(key_pairs),'exact key swaps')
if __name__=='__main__':main()
