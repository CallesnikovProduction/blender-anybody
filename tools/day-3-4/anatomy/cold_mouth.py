"""Cold evaluated candidate proof. Historical Scene19 is native control.
No external resources, no personal references, no editing/saving assets.
"""
import bpy,numpy as np,sys,json,hashlib,collections
from pathlib import Path
w=Path(__file__).parent;sys.path.insert(0,str(w));from mouth_geometry import native,tree,nonincident,edges,area_normal,FACE,KEY
from refine_lip_boundary import attr_values
s0=next(s for s in bpy.data.scenes if s.name.startswith('19 |'));s1=next(s for s in bpy.data.scenes if s.name.startswith('20 |'));tag='L2' if bpy.data.filepath.endswith('L2.blend') else 'L1'
def collect(s,p):
 bpy.context.window.scene=s;bpy.context.view_layer.update();res={}
 for o in s.objects:
  if o.type!='MESH' or not o.name.startswith(p+' | '):continue
  k=o.name.split(' | ',1)[1];res[k]={'native':native(o),'basis':np.array([tuple(v.co) for v in o.data.vertices]),'polys':np.array([tuple(f.vertices) for f in o.data.polygons]),'smooth':[f.use_smooth for f in o.data.polygons],'slots':[(m.link,m.material.name if m.material else None) for m in o.material_slots],'mat':[f.material_index for f in o.data.polygons],'attrs':{a.name:attr_values(a)[1] for a in o.data.attributes if not a.name.startswith('.') and a.domain=='POINT' and a.name!='position'},'keys':{k.name:(k.value,k.relative_key.name,np.array([tuple(v.co) for v in k.data])) for k in o.data.shape_keys.key_blocks} if o.data.shape_keys else {},'groups':[(g.name,g.lock_weight,[(v.index,k.weight) for v in o.data.vertices for k in v.groups if k.group==g.index]) for g in o.vertex_groups],'matrix_world':np.array(o.matrix_world), 'uv':[a.name for a in o.data.uv_layers]}
 return res
A=collect(s0,'D33');B=collect(s1,'D34');a,b=A[FACE],B[FACE];p,t,mat,_=a['native'];q,u,mat1,_=b['native'];N=len(p);F=len(t);delta=q[:N]-p;plan=np.load(w/'mouth-pilot-plan.npz');x=np.load(w/'native-features.npz');assert np.array_equal(p,x['face']) and np.array_equal(t,x['face_tri'])
map_=json.loads((w/'refine-report.json').read_text()) if tag=='L2' else None;split=map_['split_original_triangles'] if map_ else [];unch=np.setdiff1d(np.arange(F),split);ids=np.asarray(json.loads((w/'mouth-config.json').read_text())['vertex_ids']);protected=np.setdiff1d(np.arange(N),ids)
static={}
for k in sorted(A.keys()&B.keys()-{FACE}):
 x,y=A[k],B[k];static[k]={'xyz_exact':bool(np.array_equal(x['native'][0],y['native'][0])),'tri_exact':bool(np.array_equal(x['native'][1],y['native'][1])),'raw_exact':bool(np.array_equal(x['basis'],y['basis'])),'mats_exact':x['slots']==y['slots'] and x['mat']==y['mat'],'attrs_exact':x['attrs'].keys()==y['attrs'].keys() and all(np.array_equal(x['attrs'][k],y['attrs'][k]) for k in x['attrs']),'key_exact':x['keys'].keys()==y['keys'].keys() and all(x['keys'][k][:2]==y['keys'][k][:2] and np.array_equal(x['keys'][k][2],y['keys'][k][2]) for k in x['keys'])}
oldT,newT=tree(p,t),tree(q,u);contacts={}
for k in static:
 X,Y=tree(*A[k]['native'][:2]),tree(*B[k]['native'][:2]);h,j=set(oldT.overlap(X)),set(newT.overlap(Y))
 if h or j:contacts[k]=[len(h),len(j),len(j-h),len(h-j)]
old_key_exact=all(k in b['keys'] and a['keys'][k][:2]==b['keys'][k][:2] and np.array_equal(a['keys'][k][2],b['keys'][k][2][:N]) for k in a['keys']);old_attr_exact=all(k in b['attrs'] and np.array_equal(a['attrs'][k],b['attrs'][k][:N]) for k in a['attrs']);
roles={}
for name in ('Lashes • strand groom','Brows • strand groom','Scalp • strand groom'):
 x=s0.objects['D33 | '+name].data;y=s1.objects['D34 | '+name].data
 def cs(d):return {a.name:attr_values(a)[1] for a in d.attributes if a.name.startswith('d33_') or a.name in ('position','radius')}
 xx,yy=cs(x),cs(y);ti=yy['d33_attach_triangle'];fi=np.ones(len(ti),bool) if 'd33_attach_owner' not in yy else yy['d33_attach_owner']==0
 roles[name]={'attrs_exact':xx.keys()==yy.keys() and all(np.array_equal(xx[k],yy[k]) for k in xx),'face_attach_count':int(fi.sum()),'split_hits':int(np.isin(ti[fi],split).sum())}
report={'source_sha':hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest(),'tag':tag,'scene':s1.name,'n_old_new':[N,len(q)],'t_old_new':[F,len(u)],'static':static,'indexed_original_state':{'raw_mesh_exact':bool(np.array_equal(a['basis'],b['basis'][:N])),'old_keys_exact':old_key_exact,'old_point_attributes_exact':old_attr_exact,'old_groups_exact':a['groups']==b['groups'],'old_triangles_outside_split_exact':bool(np.array_equal(t[unch],u[unch])),'old_material_slots_exact':a['slots']==b['slots'],'old_material_face_ids_exact':a['mat']==b['mat'][:F],'existing_smooth_exact':a['smooth']==b['smooth'][:F],'old_uv_exact':a['uv']==b['uv'],'matrix_exact':bool(np.array_equal(a['matrix_world'],b['matrix_world'])),'projected_XZ_exact_old':bool(np.array_equal(q[:N][:,[0,2]],p[:,[0,2]])),'protected_xyz_exact':bool(np.array_equal(q[protected],p[protected])),'replay_l1_plan_um':float(np.max(np.linalg.norm(q[:N]-plan['face'],axis=1))*1e6),'old_max_delta_mm':float(np.max(np.linalg.norm(delta,axis=1))*1e3),'key_values':{k:v[0] for k,v in b['keys'].items()}},'static_contact_pairs':contacts,'nonincident_self_old_new':[len(nonincident(oldT,t)),len(nonincident(newT,u))],'groom':roles}
if map_:
 md=map_['new_midpoints'];expected=np.array([(q[m['parents'][0]]+q[m['parents'][1]])*.5+np.array(m['offset_world_m']) for m in md]);report['new_midpoint_native_error_um']=float(np.max(np.linalg.norm(q[N:]-expected,axis=1))*1e6);report['new_material_face_mapping_exact']=all(all(mat1[int(c)]==mat[int(k)] for c in children) for k,children in map_['original_to_children'].items())
report['cold_pass']=all(all(x.values()) for x in static.values()) and all(v for k,v in report['indexed_original_state'].items() if isinstance(v,bool)) and report['indexed_original_state']['replay_l1_plan_um']<.1 and all(v[2]==v[3]==0 for v in contacts.values()) and report['nonincident_self_old_new']==[0,0] and all(x['attrs_exact'] and x['split_hits']==0 for x in roles.values()) and (not map_ or (report['new_material_face_mapping_exact'] and report['new_midpoint_native_error_um']<.1))
(w/f'cold-{tag}.json').write_text(json.dumps(report,indent=2));print('COLD_MOUTH',report['cold_pass'],report['indexed_original_state'],report['nonincident_self_old_new'],report['groom'],report.get('new_midpoint_native_error_um'),flush=True);assert report['cold_pass']
