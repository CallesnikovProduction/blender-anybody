"""Export actual evaluated neutral unified mesh and protected parent union.
Generic native probe; runtime parameters are supplied via command arguments.
"""
from __future__ import annotations
import argparse,sys,json,itertools,hashlib
from pathlib import Path
import bpy,numpy as np
p=argparse.ArgumentParser();p.add_argument('--helpers',type=Path,required=True);p.add_argument('--scene',required=True);p.add_argument('--prefix',required=True);p.add_argument('--map',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--key-names',type=Path,required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
sys.path.insert(0,str(a.helpers));import refine_native as R
s=bpy.data.scenes[a.scene];bpy.context.window.scene=s;bpy.context.window.view_layer=s.view_layers['Daylight | dressed study'];bpy.context.view_layer.update()
o=s.objects[a.prefix+' | '+R.F];assert o.data.users==1 and not o.data.has_custom_normals and a.prefix+' | '+R.S not in s.objects
c=json.loads(a.key_names.read_text());K=o.data.shape_keys.key_blocks;saved={k.name:float(k.value)for k in K if k.name!='Basis'}
assert all(K[k].value==0 for k in c['inactive_keys']);assert all(K[k].relative_key.name=='Basis'for k in saved)
P,T,M,N=R.native(o,True)
mp=json.loads(a.map.read_text())['apply_unified']
# Use vertex maps and duplicated IDs, no nearest spatial selection.
ff=np.asarray(mp['roles'][R.F]['old_vertex_to_unified'],int);ss=np.asarray(mp['roles'][R.S]['old_vertex_to_unified'],int);seam=np.intersect1d(ff,ss);assert len(seam)==36
E=R.edges(T);seam_edges=np.asarray(sorted(e for e,q in E.items()if set(e)<=set(seam) and len(q)==2),int)
host=set()
for ob in s.objects:
 if ob.type!='CURVES':continue
 attr=ob.data.attributes['d33_attach_triangle'];h=np.asarray([d.value for d in attr.data],int);assert np.all((h>=0)&(h<len(T)));host.update(map(int,h))
ext={ob.name:R.tree(R.native(ob)) for ob in s.objects if ob.type=='MESH' and ob!=o}
E24=set();gidx={g.index for g in o.vertex_groups if g.name.startswith('E24 ')}
for v in o.data.vertices:
 if any(g.group in gidx and g.weight>0 for g in v.groups):E24.add(v.index)
states=[saved|dict(zip([c['N1'],c['purse']],q)) for q in itertools.product((0.,.5,1.),repeat=2)]
for k in saved:
 if k not in (c['N1'],c['purse'],*c['inactive_keys']):states.extend(saved|{k:x}for x in (0.,.5,1.))
outside=set();witness=set();results=[]
for state in states:
 for k,v in state.items():K[k].value=v
 bpy.context.view_layer.update();z=R.native(o,True);assert np.array_equal(z[1],T)and np.array_equal(z[2],M);X=R.tree(z)
 pp={k:set(X.overlap(t)) for k,t in ext.items()};outside.update(i for v in pp.values() for i,j in v)
 w=R.witnesses({R.F:z},{R.F:X},c);witness.update(x[2]for x in w if x is not None);results.append({'state':state,'self':len(R.nonincident(X,T)),'contacts':{k:len(v)for k,v in pp.items()},'witnesses':len(w)})
for k,v in saved.items():K[k].value=v
bpy.context.view_layer.update();assert np.array_equal(R.native(o)[0],P)
boundary=np.unique(np.asarray([e for e,v in E.items() if len(v)==1]).ravel());host=np.asarray(sorted(host));outside=np.asarray(sorted(outside));witness=np.asarray(sorted(witness));E24=np.asarray(sorted(E24))
groups=np.unique(np.r_[host,outside,witness]);lock=np.unique(np.r_[boundary,E24,np.unique(T[groups]),np.unique(T[M!=0])]);oldT=np.asarray(mp['roles'][R.F]['old_triangle_to_unified'],int)
np.savez_compressed(a.output,P=P,T=T,M=M,N=N,seam=seam,seam_edges=seam_edges,host_triangles=host,external_triangles=outside,witness_triangles=witness,protected_vertices=lock,E24_vertices=E24,old_face_triangles=oldT,old_face_vertices=ff,keys=np.asarray([[tuple(v.co) for v in k.data] for k in K]),key_names=np.asarray([k.name for k in K]),key_values=np.asarray([k.value for k in K]),raw=np.asarray([tuple(v.co) for v in o.data.vertices]))
print(json.dumps({'verts':len(P),'tri':len(T),'seam':len(seam),'seam_edges':len(seam_edges),'host':len(host),'external':len(outside),'witness':len(witness),'locked':len(lock),'E24':len(E24),'states':results},ensure_ascii=False))
