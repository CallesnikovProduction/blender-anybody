"""Exact static embedded GLB assembly. Never transcodes mesh or source hair atlas."""
from pathlib import Path
import hashlib,json,struct,sys,copy
def H(b):return hashlib.sha256(b).hexdigest()
def load(path):
    b=path.read_bytes()
    magic,ver,n,jslen,jst=struct.unpack_from('<5I',b)
    assert (magic,ver,n,jst)==(0x46546c67,2,len(b),0x4e4f534a)
    doc=json.loads(b[20:20+jslen]);x,t=struct.unpack_from('<2I',b,20+jslen)
    assert t==0x004e4942 and 28+jslen+x==len(b)
    assert set(doc)<=set('asset scene scenes nodes meshes materials buffers accessors bufferViews images samplers textures extensionsUsed extensionsRequired extras'.split())
    assert len(doc['buffers'])==1 and 'uri' not in doc['buffers'][0]
    assert set(doc.get('extensionsUsed',[]))<=set('KHR_materials_anisotropy KHR_materials_specular'.split())
    assert all('uri' not in r and 'bufferView' in r for r in doc.get('images',[]))
    return doc,b[28+jslen:],H(b)
p,q,out=map(Path,sys.argv[1:]);a,ba,sha=load(p);b,bb,shb=load(q)
names='nodes meshes materials accessors bufferViews images samplers textures'.split()
offset={k:len(a.get(k,[])) for k in names}
def add(d,k,target=None):
 if k in d:d[k]+=offset[target or k]
def tex(obj):
 if isinstance(obj,dict):
  for k,v in obj.items():
   if k.lower().endswith('texture') and isinstance(v,dict) and 'index' in v:v['index']+=offset['textures']
   else:tex(v)
 elif isinstance(obj,list):
  for v in obj:tex(v)
def validated(doc):
  assert len(doc.get('scenes',[]))==1 and doc.get('scene',0)==0
  for mesh in doc['meshes']:
   for prim in mesh['primitives']:
    assert not prim.get('extensions') and not prim.get('targets')
for d in (a,b):validated(d)
assert len(ba)%4==0
for node in b['nodes']:
 add(node,'mesh','meshes')
 for i,v in enumerate(node.get('children',[])):node['children'][i]=v+offset['nodes']
 assert 'skin' not in node and 'camera' not in node and not node.get('extensions')
for mesh in b['meshes']:
 for prim in mesh['primitives']:
  add(prim,'indices','accessors');add(prim,'material','materials')
  for k,n in prim['attributes'].items():prim['attributes'][k]=n+offset['accessors']
for ac in b['accessors']:
 assert not ac.get('sparse')
 add(ac,'bufferView','bufferViews')
for bv in b['bufferViews']:
 assert bv['buffer']==0 and not bv.get('extensions')
 bv['byteOffset']=bv.get('byteOffset',0)+len(ba)
for img in b.get('images',[]):add(img,'bufferView','bufferViews')
for txt in b.get('textures',[]):add(txt,'source','images');add(txt,'sampler','samplers')
for m in b.get('materials',[]):tex(m)
for k in names:
 if b.get(k):a.setdefault(k,[]).extend(b[k])
a['scenes'][0]['nodes'].extend(v+offset['nodes'] for v in b['scenes'][0]['nodes'])
for k in ['extensionsUsed','extensionsRequired']:
  both=sorted(set(a.get(k,[]))|set(b.get(k,[])))
  if both:a[k]=both
binary=ba+bb
a['buffers'][0]['byteLength']=len(binary)
s=json.dumps(a,ensure_ascii=False,separators=(',',':')).encode();s+=b' ' *((-len(s))%4)
res=struct.pack('<5I',0x46546c67,2,28+len(s)+len(binary),len(s),0x4e4f534a)+s+struct.pack('<2I',len(binary),0x004e4942)+binary
out.write_bytes(res)
dec,roundtrip,fin=load(out)
assert roundtrip[:len(ba)]==ba and roundtrip[len(ba):]==bb
(out.parent/'glb-assembly.json').write_text(json.dumps({'face_static_sha':sha,'runtime_hair_sha':shb,'combined_sha':fin,
 'exact_face_binary_preserved':True,'exact_hair_binary_preserved':True,'glb_bytes':len(res),'mesh_count':len(a['meshes']),
 'image_count':len(a.get('images',[])),'extensions':a.get('extensionsUsed',[]),'scene_nodes':len(a['scenes'][0]['nodes'])},indent=2)+'\n')
print(out,fin)
