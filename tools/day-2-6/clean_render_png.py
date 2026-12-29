"""Write a metadata-free RGB copy; never overwrite a raw render."""
from pathlib import Path
import argparse,hashlib,struct
from PIL import Image,ImageChops
p=argparse.ArgumentParser()
p.add_argument('source',type=Path);p.add_argument('output',type=Path)
a=p.parse_args()
if a.source.resolve()==a.output.resolve() or a.output.exists():raise SystemExit('write to a new path only')
with Image.open(a.source) as im:
    im.load()
    if im.mode!='RGB':raise SystemExit('expected an RGB render (no implicit conversion)')
    clean=Image.frombytes('RGB',im.size,im.tobytes())
    a.output.parent.mkdir(exist_ok=True,parents=True)
    clean.save(a.output,format='PNG',optimize=True)
    with Image.open(a.output) as result:
        result.load()
        if clean.size!=result.size or clean.mode!=result.mode or ImageChops.difference(clean,result).getbbox():raise SystemExit('pixel verification failed')
blob=a.output.read_bytes(); off=8; chunks=set()
while off<len(blob):
    size,key=struct.unpack_from('>I4s',blob,off); chunks.add(key);off+=12+size
if chunks!={b'IHDR',b'IDAT',b'IEND'}:raise SystemExit(f'unexpected ancillary chunks: {chunks!r}')
print(f'RGB pixels identical, no PNG ancillary metadata. SHA256 {hashlib.sha256(blob).hexdigest()}')
