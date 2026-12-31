"""Apply the explicitly approved shared-carrier geometric field on exact T0.
One coupled native static shape key; original normals/materials/attrs untouched.
All model-specific arrays and admissible bounds are private runtime inputs.
"""
from __future__ import annotations
import bpy,numpy as np,itertools,collections,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent));from refine_native import F,S,ROLES,native,fingerprint,tree,contact_state,witnesses,witness_equal,geom,edges,attrvals,nonincident
KEY='D42 | Connected cheek and jaw • continuous study'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def snap(o):
 m=o.data;K=m.shape_keys.key_blocks;return dict(raw=np.asarray([tuple(v.co)for v in m.vertices]),keys={k.name:(np.asarray([tuple(v.co)for v in k.data]),k.relative_key.name,k.vertex_group,k.value)for k in K},edges=np.asarray([tuple(e.vertices)for e in m.edges]),loops=np.asarray([(l.vertex_index,l.edge_index)for l in m.loops]),groups={g.name:sorted((v.index,float(a.weight))for v in m.vertices for a in v.groups if a.group==g.index)for g in o.vertex_groups},attrs={a.name:attrvals(a)[1]for a in m.attributes if not a.name.startswith('.') and a.name!='position'and a.data_type in ('FLOAT','FLOAT_VECTOR','FLOAT_COLOR','BYTE_COLOR','INT','BOOLEAN','FLOAT2')},custom=m.has_custom_normals,uv={u.name:np.asarray([tuple(x.uv)for x in u.data])for u in m.uv_layers},active=o.active_shape_key_index)
def compare_snap(o,a):
 b=snap(o);assert a['custom']==b['custom'] and a['groups']==b['groups'] and np.array_equal(a['edges'],b['edges']) and np.array_equal(a['loops'],b['loops'])and np.array_equal(a['raw'],b['raw']);assert a['attrs'].keys()==b['attrs'].keys()and a['uv'].keys()==b['uv'].keys();assert all(np.array_equal(v,b['attrs'][k])for k,v in a['attrs'].items())and all(np.array_equal(v,b['uv'][k])for k,v in a['uv'].items());assert all(k in b['keys']and np.array_equal(v[0],b['keys'][k][0])and v[1:]==b['keys'][k][1:]for k,v in a['keys'].items())
def angles(N,ll):return np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',N[ll[:,0]],N[ll[:,1]]),-1,1)))

def apply_fair(scene,prefix,config,selected=1.):
 c=config;assert scene.name.startswith('29 |');w=bpy.context.window;prev=w.scene;w.scene=scene;bpy.context.view_layer.update();O={r:scene.objects[prefix+' | '+r]for r in ROLES};new=[];driver=None
 try:
  assert digest(c['field_path'])==c['field_sha256'] and digest(c['map_path'])==c['map_sha256'];src=np.load(c['field_path']);J=json.loads(Path(c['map_path']).read_text());seam=np.asarray(J['seam_old_new_pairs']);D={r:np.asarray(src[r+'_delta'],float)for r in ROLES};L={r:np.asarray(c['locked_vertices'][r],int)for r in ROLES};A={r:native(o,True)for r,o in O.items()};ss={r:snap(o)for r,o in O.items()};host={r:set()for r in ROLES};active={};af={};ee={}
  for r,o in O.items():
   assert set(o.users_scene)=={scene} and o.data.users==1 and o.data.shape_keys and not o.modifiers and KEY not in o.data.shape_keys.key_blocks
   assert fingerprint(A[r])==c['native_fingerprints'][r] and np.array_equal(A[r][1],np.asarray(J['maps'][r]['new_triangles']))
   d=D[r];assert d.shape==A[r][0].shape and np.all(np.isfinite(d)) and not np.any(d[L[r]]) and np.linalg.norm(d,axis=1).max()*1000<=c['max_delta_mm'][r]
   active[r]=np.linalg.norm(d,axis=1)>1e-10;af[r]=active[r][A[r][1]].any(1);assert [int(active[r].sum()),int(af[r].sum())]==c['expected_counts'][r] and np.all(A[r][2][af[r]]==0)
   E=edges(A[r][1]);ed=np.array([e for e,v in E.items()if len(v)==2 and af[r][v].any()]);ll=np.array([E[tuple(e)]for e in ed]);le=np.linalg.norm(A[r][0][ed[:,0]]-A[r][0][ed[:,1]],axis=1)*1000;ee[r]=(ll,le)
  assert not np.any(D[F][seam[:,0]])and not np.any(D[S][seam[:,1]])
  for o in scene.objects:
   if o.type!='CURVES' or not o.name.startswith(prefix+' | '):continue
   at=o.data.attributes;t=np.asarray([v.value for v in at['d33_attach_triangle'].data]);ow=at.get('d33_attach_owner');f=np.ones(len(t),bool)if ow is None else np.asarray([v.value for v in ow.data])==0;host[F].update(t[f].tolist());host[S].update(t[~f].tolist())
  for r in ROLES:
   assert sorted(host[r])==J['maps'][r]['host_parent_triangles'] and not np.any(af[r][sorted(host[r])]);locked_parent=J['maps'][r]['locked_parent_triangles'];assert not np.any(af[r][np.isin(J['maps'][r]['triangle_parent'],locked_parent)])
  fk=O[F].data.shape_keys.key_blocks;nk=fk[c['key_names']['N1']];pk=fk[c['key_names']['purse']];assert nk.value==1. and pk.value==0.;refs={};others={}
  for o in scene.objects:
   if o.type=='MESH' and o not in O.values()and o.name.startswith(prefix+' | '):others[o.name]=native(o);refs[o.name]=tree(others[o.name])
  base={}
  for n,p in itertools.product((0.,.5,1.),repeat=2):
   nk.value=n;pk.value=p;bpy.context.view_layer.update();b={r:native(o,True)for r,o in O.items()};X,z,selfs=contact_state(b,refs);assert not any(selfs.values());base[n,p]=(b,z,selfs,witnesses(b,X,c))
  nk.value=1.;pk.value=0.;bpy.context.view_layer.update();assert all(np.array_equal(native(o)[0],A[r][0])for r,o in O.items());keys={}
  for r,o in O.items():
   k=o.shape_key_add(name=KEY,from_mix=False);new.append((r,k));B=o.data.shape_keys.key_blocks[0];k.relative_key=B;raw=np.asarray([tuple(v.co)for v in B.data]);inv=np.asarray(o.matrix_world.inverted().to_3x3());k.data.foreach_set('co',(raw+D[r]@inv.T).astype(np.float32).ravel());k.slider_min=0.;k.slider_max=1.;k.value=0.;keys[r]=k
  fc=keys[S].driver_add('value');driver=fc.driver;driver.type='AVERAGE';var=driver.variables.new();var.name='coupled_face';var.type='SINGLE_PROP';t=var.targets[0];t.id_type='KEY';t.id=O[F].data.shape_keys;t.data_path=keys[F].path_from_id('value');rr=[]
  for n,p in itertools.product((0.,.5,1.),repeat=2):
   nk.value=n;pk.value=p;b,z,selfs,ww=base[n,p]
   for v in (0.,.5,1.,0.):
    keys[F].value=v;bpy.context.view_layer.update();assert abs(keys[S].value-v)<1e-8;q={r:native(o,True)for r,o in O.items()};stats={}
    for r in ROLES:
     P,T,M,N=b[r];R,U,V,W=q[r];d=D[r];assert np.array_equal(T,U)and np.array_equal(M,V)and np.array_equal(R[L[r]],P[L[r]]);err=float(np.max(np.linalg.norm(R-P-v*d,axis=1)));assert err<c['max_replay_m'];
     if v==0.:assert np.array_equal(R,P) and np.array_equal(W,N)
     a,no=geom(P,T);a1,nn=geom(R,T);ratio=a1/a;dot=np.einsum('ij,ij->i',no,nn);ll,le=ee[r];a0=angles(no,ll);an=angles(nn,ll);growth=an-a0;assert min(ratio[af[r]])>=c['area_min'] and max(ratio[af[r]])<=c['area_max'] and min(dot[af[r]])>=c['normal_dot_min'] and max(growth)<=c['max_dihedral_growth_deg'] and not np.any((an>90)&(a0<=90)),('C1 geometry gate',n,p,v,r,float(min(ratio[af[r]])),float(max(growth)))
     hi=(a0>10)&(le>3);long=le>10;st=dict(replay_nm=err*1e9,area_minmax=[float(min(ratio[af[r]])),float(max(ratio[af[r]]))],normal_dot_min=float(min(dot[af[r]])),max_dihedral_growth_deg=float(max(growth)),sharp_p95_old_new=[float(np.percentile(a0[hi],95)),float(np.percentile(an[hi],95))],long_p95_old_new=[float(np.percentile(a0[long],95)),float(np.percentile(an[long],95))]);stats[r]=st
     if n==1. and p==0. and v==1.:assert st['sharp_p95_old_new'][1]<=st['sharp_p95_old_new'][0] and st['long_p95_old_new'][1]<=st['long_p95_old_new'][0],('neutral fairing tail regression',r,st)
    X,qp,s1=contact_state(q,refs);assert z==qp and selfs==s1,('C1 actual contact/self drift',n,p,v,[(str(k),sorted(qp[k]-a)[:12],sorted(a-qp[k])[:12])for k,a in z.items()if a!=qp[k]],[(r,len(s1[r]-selfs[r]))for r in ROLES]);witness_equal(ww,witnesses(q,X,c),np.arange(len(b[F][1])),c['max_replay_m'])
    oldseam=b[F][0][seam[:,0]]-b[S][0][seam[:,1]];newseam=q[F][0][seam[:,0]]-q[S][0][seam[:,1]];assert np.array_equal(oldseam,newseam);rr.append(dict(N1=n,purse=p,new=v,support=float(keys[S].value),stats=stats,contact_pair_sets_exact=True,self_exact=True,closure_and_tip_exact=True,seam_gap_nm=float(np.max(np.linalg.norm(newseam,axis=1))*1e9),seam_parent_derivative_exact=True))
  nk.value=1.;pk.value=0.;keys[F].value=0.;bpy.context.view_layer.update()
  for r,o in O.items():compare_snap(o,ss[r]);assert np.array_equal(native(o,True)[0],A[r][0]);o.active_shape_key_index=ss[r]['active']
  for o in scene.objects:
   if o.name in others:assert fingerprint(native(o))==fingerprint(others[o.name])
  keys[F].value=selected;bpy.context.view_layer.update();assert abs(keys[S].value-selected)<1e-8
  return dict(key=KEY,selected=selected,support_driver='native single-property static coupling',states=rr,old_raw_keys_attrs_groups_topology_exact=True,all_other_meshes_exact=True,all_groom_hosts_exact=True,face_and_support_moved_ids={r:np.flatnonzero(active[r]).tolist()for r in ROLES},affected_triangles={r:np.flatnonzero(af[r]).tolist()for r in ROLES},field_sha256=c['field_sha256'],topology_map_sha256=c['map_sha256'],no_new_custom_normal_assignment=True)
 except:
  if driver:
   try:keys[S].driver_remove('value')
   except Exception:pass
  for r,k in reversed(new):O[r].shape_key_remove(k)
  bpy.context.view_layer.update();raise
 finally:w.scene=prev
