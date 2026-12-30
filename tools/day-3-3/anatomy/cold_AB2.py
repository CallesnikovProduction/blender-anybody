"""Actual cold S19 A+B against historical S16, selected key state only."""
import bpy,numpy as np,json,sys,hashlib
from pathlib import Path
w=Path(__file__).parent;sys.path.insert(0,str(w))
from cranial_mass import FACE,SUPPORT,KEY,native,tree,nonincident,seam_edges
from lower_gentle import KEY as LOWER_KEY
s0=next(s for s in bpy.data.scenes if s.name.startswith('16 |'));s1=next(s for s in bpy.data.scenes if s.name.startswith('19 |'))
def collect(scene,prefix):
 bpy.context.window.scene=scene;bpy.context.view_layer.update()
 out={}
 for o in scene.objects:
  if o.type!='MESH' or not o.name.startswith(prefix+' | '):continue
  name=o.name.split(' | ',1)[1]
  out[name]={'native':native(o),'basis':np.array([v.co[:] for v in o.data.vertices],np.float32),'topo':[tuple(p.vertices) for p in o.data.polygons],'slots':[(m.link,m.material.name if m.material else None) for m in o.material_slots],'pmi':[p.material_index for p in o.data.polygons],'uv':[(a.name,np.array([tuple(x.uv) for x in a.data],np.float32)) for a in o.data.uv_layers],'color':[(a.name,np.array([tuple(x.color) for x in a.data],np.float32)) for a in o.data.color_attributes],'keys':{k.name:(k.value,k.relative_key.name if k.relative_key else None,np.array([v.co[:] for v in k.data],np.float32)) for k in o.data.shape_keys.key_blocks} if o.data.shape_keys else {},'transform':np.array(o.matrix_world)}
 return out
a=collect(s0,'D210');b=collect(s1,'D33');out={'sha256':hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest(),'static':{},'affected':{}}
for n in a.keys()&b.keys():
 x,y=a[n],b[n];eq=lambda k:bool(np.array_equal(x[k],y[k]))
 m={'basis_exact':eq('basis'),'topology_exact':x['topo']==y['topo'],'material_exact':x['slots']==y['slots'] and x['pmi']==y['pmi'],'uv_exact':len(x['uv'])==len(y['uv']) and all(k==j and np.array_equal(u,v) for (k,u),(j,v) in zip(x['uv'],y['uv'])),'color_exact':len(x['color'])==len(y['color']) and all(k==j and np.array_equal(u,v) for (k,u),(j,v) in zip(x['color'],y['color'])),'old_keys_exact':all(k in y['keys'] and x['keys'][k][:2]==y['keys'][k][:2] and np.array_equal(x['keys'][k][2],y['keys'][k][2]) for k in x['keys']),'transform_exact':eq('transform'),'eval_exact':bool(np.array_equal(x['native'][0],y['native'][0]))}
 if n not in (FACE,SUPPORT):out['static'][n]=m
 else:
  z=x['native'][0];q=y['native'][0];f=x['native'][1];T,U=tree(z,f),tree(q,f)
  m['actual_changed_xyz']=int(np.count_nonzero(np.linalg.norm(q-z,axis=1)>1e-7));m['max_mm']=float(np.max(np.linalg.norm(q-z,axis=1))*1e3);m['max_xy_mm']=float(np.max(np.linalg.norm((q-z)[:,:2],axis=1))*1e3);m['new_self']=len(nonincident(U,f)-nonincident(T,f));m['static_contact_delta']={}
  for k in a.keys()&b.keys()-{FACE,SUPPORT}:
   if k in (FACE,SUPPORT):continue
   p0,p1=tree(*a[k]['native'][:2]),tree(*b[k]['native'][:2]);h,j=set(T.overlap(p0)),set(U.overlap(p1))
   if h or j:m['static_contact_delta'][k]=[len(h),len(j),len(j-h),len(h-j)]
  m['key_values']={k:x[0] for k,x in y['keys'].items()}
  out['affected'][n]=m
f0,su0=a[FACE]['native'],a[SUPPORT]['native'];f1,su1=b[FACE]['native'],b[SUPPORT]['native'];so=s1.objects['D33 | '+SUPPORT];fo=s1.objects['D33 | '+FACE]
group=so.vertex_groups['FaceRim_36_original_indices'];si=np.array([v.index for v in so.data.vertices if any(g.group==group.index for g in v.groups)]);fi=np.linalg.norm(su0[0][si,None]-f0[0][None,:],axis=2).argmin(1)
def angle(a,b):return np.degrees(np.arccos(np.clip(np.sum(a*b,axis=1),-1,1)))
out['seam']={'gap_before_um':float(np.linalg.norm(f0[0][fi]-su0[0][si],axis=1).max()*1e6),'gap_after_um':float(np.linalg.norm(f1[0][fi]-su1[0][si],axis=1).max()*1e6),'max_corner_before_deg':float(angle(f0[2][fi],su0[2][si]).max()),'max_corner_after_deg':float(angle(f1[2][fi],su1[2][si]).max()),'max_corner_growth_deg':float((angle(f1[2][fi],su1[2][si])-angle(f0[2][fi],su0[2][si])).max())}
grp=[v.index for v in fo.data.vertices if any(g.weight>0 for g in v.groups)]
out['E24_exact']=bool(np.array_equal(f0[0][grp],f1[0][grp]));out['E24_n']=len(grp)
socket=so.vertex_groups['Socket_boundary_66'];ss=[v.index for v in so.data.vertices if any(g.group==socket.index for g in v.groups)]
out['neck_socket_exact']=bool(np.array_equal(su0[0][ss],su1[0][ss]))
lip=[0,11,12,13,14,15,16,17,37,39,40,61,78,82,87,91,95,146,178,181,185,267,269,270,291,308,312,317,321,324,375,402,405,409,415]
out['lip_exact']=bool(np.array_equal(f0[0][lip],f1[0][lip]))
Q=np.load(w/'gentle-pilot.npz')
out['native_replay_um']={FACE:float(np.linalg.norm(f1[0]-Q['face'],axis=1).max()*1e6),SUPPORT:float(np.linalg.norm(su1[0]-Q['support'],axis=1).max()*1e6)}
# Geometry reversal is exact; custom normal fan is only certified at selected B=1.
bpy.context.window.scene=s1;bpy.context.view_layer.update()
for o in (fo,so):o.data.shape_keys.key_blocks[LOWER_KEY].value=0.
bpy.context.view_layer.update()
Q=np.load(w/'cranial-pilot.npz');x,y=native(fo),native(so)
out['lower_zero_geometry_reversal_um']={FACE:float(np.linalg.norm(x[0]-Q['face'],axis=1).max()*1e6),SUPPORT:float(np.linalg.norm(y[0]-Q['support'],axis=1).max()*1e6)}
out['lower_zero_noncertified_custom_seam_max_deg']=float(angle(x[2][fi],y[2][si]).max())
for o in (fo,so):o.data.shape_keys.key_blocks[LOWER_KEY].value=1.
print(json.dumps(out,indent=2),flush=True);(w/'cold-AB2.json').write_text(json.dumps(out,indent=2))
