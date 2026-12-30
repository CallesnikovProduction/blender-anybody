"""Scrub stale UI source-name tails in Blender 4.3 native files, without touching scene data.

This is intentionally pinned to one validated 64-bit little-endian SDNA layout.
Checked offsets are inside the FileSelectParams and View3D UI structures only.
"""
import argparse, re, struct
from pathlib import Path
import zstandard as zstd

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('source',type=Path);p.add_argument('out',type=Path);p.add_argument('--max-bytes',type=int,default=180_000_000);a=p.parse_args()
assert 1_000_000<=a.max_bytes<=300_000_000
assert a.source.resolve()!=a.out.resolve() and not a.out.exists()
with a.source.open('rb') as f, zstd.ZstdDecompressor().stream_reader(f,read_across_frames=True) as src:
    data=bytearray(src.read(a.max_bytes+1))
assert len(data)<=a.max_bytes and data[:12]==b'BLENDER-v403'
header=struct.Struct('<4sIQII');blocks=[];i=12
while i+header.size<=len(data):
    code,n,_,id,nr=header.unpack_from(data,i);start=i+header.size;end=start+n
    assert end<=len(data);blocks.append((code,start,end,id,nr));i=end
    if code==b'ENDB': break
assert blocks[-1][0]==b'ENDB'
dna=[z for z in blocks if z[0]==b'DNA1'];assert len(dna)==1
_,start,end,_,_=dna[0];d=bytes(data[start:end])
def table(tag,off):
    assert d[off:off+4]==tag
    n=struct.unpack_from('<I',d,off+4)[0]
    v=d[off+8:].split(b'\0',n)[:n];assert len(v)==n
    return v,(off+8+sum(len(s)+1 for s in v)+3)//4*4
assert d[:4]==b'SDNA'
names,i=table(b'NAME',4);types,i=table(b'TYPE',i)
assert d[i:i+4]==b'TLEN';lens=struct.unpack_from(f'<{len(types)}H',d,i+4);i=(i+4+2*len(types)+3)//4*4
assert d[i:i+4]==b'STRC';n=struct.unpack_from('<I',d,i+4)[0];i+=8
schemas={}
for idx in range(n):
    tid,num=struct.unpack_from('<HH',d,i);i+=4
    fields=[]
    for j in range(num):
        ft,fn=struct.unpack_from('<HH',d,i);i+=4;fields.append((types[ft],names[fn]))
    schemas[idx]=(types[tid],lens[tid],fields)
changed={}
photo=re.compile(rb'\.(?:jpe?g|webp|mov|mp4)(?![A-Za-z0-9])',re.I)
for code,start,end,id,nr in blocks:
    if code!=b'DATA' or id not in schemas:continue
    ty,length,fields=schemas[id]
    if ty==b'FileSelectParams':
        assert fields[:2]==[(b'char',b'title[96]'),(b'char',b'dir[1090]')]
        assert end-start==length*nr and 1186<=length
        for offset in range(start+96,end,length):
            if any(data[offset:offset+1090]):
                data[offset:offset+1090]=bytes(1090);changed['FileSelectParams']=changed.get('FileSelectParams',0)+1
    elif ty==b'View3D':
        sh=[x for x in schemas.values() if x[0]==b'View3DShading']
        assert len(sh)==1 and (b'View3DShading',b'shading') in fields
        assert (b'char',b'studio_light[256]') in sh[0][2] and (b'char',b'matcap[256]') in sh[0][2]
        assert length==1400 and end-start==length*nr and nr==1
        for offset in (292,804):
            beg=start+offset;old=data[beg:beg+256]
            if photo.search(old):
                current=bytes(old).split(b'\0',1)[0]
                if photo.search(current):
                    assert offset==804
                    current=b'basic_1.exr'
                data[beg:beg+256]=current.ljust(256,b'\0');changed['View3D.shading']=changed.get('View3D.shading',0)+1
if photo.search(data):raise RuntimeError('Media-like string remains outside known UI field.')
path=re.compile(rb"(?<![A-Za-z0-9._/-])/(?:home|workspace|tmp|Users|mnt|var|root|private)/[A-Za-z0-9_.-]|[A-Za-z]:\\(?:Users|Documents|Downloads|Desktop)\\",re.I)
if path.search(data):raise RuntimeError('A machine path is still embedded; no output written.')
if re.search(rb'(?:https?://[^\x00\s]*tiktok|private-input|working-refs|frames\.json)',data,re.I):
    raise RuntimeError('A private-source-like token remains.')
with a.out.open('xb') as f:
    f.write(zstd.ZstdCompressor(level=7).compress(data))
print(changed)
