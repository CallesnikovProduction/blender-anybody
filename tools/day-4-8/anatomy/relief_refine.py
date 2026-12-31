"""Conforming one-carrier linear refinement, with explicit model-local protected
parents and fixed old native graph. No personal reference or fit parameters.
"""
import bpy,numpy as np,sys,json,collections,hashlib
from pathlib import Path
F='FaceFit and folded lid margins'
def sha(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def helpers(c):
 sys.path.insert(0,str(Path(c['helper_path']).resolve()))
 import refine_native as R
 import adaptive_refine as A
 return R,A
def basal_origins(c):
 return [(float(x)*.001,float(y)*.001,float(c['basal_origin_z_mm'])*.001) for x in np.linspace(*c['basal_x_mm']) for y in np.linspace(*c['basal_y_mm'])]
def basal(R,X,M,c):
 out=[]
 for p in basal_origins(c):
  h,_,i,_=X.ray_cast(p,(0,0,1),.5)
  out.append(None if h is None else (float(h.z),int(M[i]),int(i)))
 return out
def setstate(o,save,st):
 for k,v in save.items():o.data.shape_keys.key_blocks[k].value=st.get(k,v)
 bpy.context.view_layer.update()
def protected(a,c,R,A):
 P,T,M=a[F+'__P'],a[F+'__T'],a[F+'__M'];n=len(P)
 hosts=set()
 for r in ('Scalp • strand groom','Brows • strand groom','Lashes • strand groom'):
  hosts.update(a[r+'__attr__d33_attach_triangle'].tolist())
 external=set(a[F+'__external_contact_parents'].tolist());e24=set()
 for k in a.files:
  if k.startswith(F+'__group__E24 '):e24.update(np.flatnonzero(a[k]>0).tolist())
 # Preserve true nasal tip/nostril core and attachment/eye/closure parents.
 v=P*1000.;lo=c['core_abs_x_max_mm'];med=c['core_anterior_y_mm'];z0,z1=c['core_z_mm'];core=np.flatnonzero((abs(v[:,0])<=lo)&(v[:,1]<=med)&(v[:,2]>=z0)&(v[:,2]<=z1))
 pp=set(np.flatnonzero(np.isin(T,np.r_[list(e24),core]).any(1)))|set(np.flatnonzero(M!=0))|hosts|external
 ow=set();bw=set()
 for i in range(c['expected_states']):
  q=(a[F+'__state_'+str(i)+'__P'],T,M,None);X=R.tree(q)
  ow.update(z[2] for z in R.witnesses({F:q},{F:X},c)if z is not None)
  bw.update(z[2] for z in basal(R,X,M,c)if z is not None)
 pp|=ow|bw
 # Keep all inherited mesh boundary parents exact. Existing weld is interior.
 E=A.edges(T);pp|={v[0]for e,v in E.items()if len(v)==1}
 return np.array(sorted(pp),int),{'host_parents':sorted(hosts),'external_parents':sorted(external),'oral_tip_parents':sorted(ow),'basal_parents':sorted(bw),'e24_vertices':sorted(e24),'nasal_core_vertices':core.tolist()}
def plan(a,c,R,A):
 P,T=a[F+'__P'],a[F+'__T'];lock,meta=protected(a,c,R,A);locked=set(lock);E=A.edges(T)
 keys=np.asarray(sorted(E),int);Q=P[keys]*1000.;m=Q.mean(1);x,y,z=m.T;chart=np.c_[abs(x),y,z]
 scores=[]
 for b in c['resolution_lobes_mm']:
  scores.append(np.exp(-.5*np.sum(((chart-np.asarray(b['center']))/np.asarray(b['sigma']))**2,axis=1)))
 score=np.max(scores,axis=0);length=np.linalg.norm(Q[:,1]-Q[:,0],axis=1);target=c['fine_edge_mm']+(c['coarse_edge_mm']-c['fine_edge_mm'])*(1-score)
 xx0,xx1=c['domain_abs_x_mm'];zz0,zz1=c['domain_z_mm'];yy0,yy1=c['domain_y_mm'];inside=(abs(x)>=xx0)&(abs(x)<=xx1)&(y>=yy0)&(y<=yy1)&(z>=zz0)&(z<=zz1)
 chosen={tuple(e)for e,b,d,l,t in zip(keys,score,inside,length,target)if b>c['minimum_lobe_score'] and d and l>t and len(E[tuple(e)])==2 and not(set(E[tuple(e)])&locked)}
 q=A.subdivide(P,T,chosen);assert not(set(q['split'])&locked)
 return q,lock,meta
def snapshot(R,o,refs,c):
 q=R.native(o,True);X=R.tree(q);return q,R.nonincident(X,q[1]),{n:set(X.overlap(b))for n,b in refs.items()},R.witnesses({F:q},{F:X},c),basal(R,X,q[2],c)
def mapped_self(ss,parent):
 return {tuple(sorted((int(parent[i]),int(parent[j]))))for i,j in ss}
def apply_refine(scene,prefix,config):
 c=config;R,A=helpers(c);assert scene.name.startswith(c['scene_number']+' |') and sha(c['native_path'])==c['native_sha256'];a=np.load(c['native_path']);bpy.context.window.scene=scene;bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study'];bpy.context.view_layer.update();o=scene.objects[prefix+' | '+F]
 assert o.data.users==1 and set(o.users_scene)=={scene} and not o.modifiers and not o.data.has_custom_normals and np.array_equal(np.array(o.matrix_world),np.eye(4));P,T,M,N=R.native(o,True);assert all(np.array_equal(x,y)for x,y in zip((P,T,M),(a[F+'__P'],a[F+'__T'],a[F+'__M'])))
 q,lock,meta=plan(a,c,R,A);parent=q['parent'];assert np.array_equal(q['T'][lock],T[lock]);cf=dict(c);cf['edge_order']={F:q['edge_order'].tolist()};save={k.name:float(k.value)for k in o.data.shape_keys.key_blocks if k.name!='Basis'};states=json.loads(Path(c['states_path']).read_text())['states'];assert len(states)==c['expected_states']
 others={x.name:R.native(x,True)for x in scene.objects if x.type=='MESH'and x!=o};refs={n:R.tree(z)for n,z in others.items()};base=[]
 for st in states:
  setstate(o,save,st);base.append(snapshot(R,o,refs,c))
 setstate(o,save,{});old,new,ee=R.mesh_build(o,F,q,(P,T,M,N),cf);assert not o.data.has_custom_normals
 reports=[]
 for st,(Z,ss0,cc0,w0,b0)in zip(states,base):
  setstate(o,save,st);X,ss,cc,w,b=snapshot(R,o,refs,c);expected=R.interp(Z[0],q['mids']);err=float(np.linalg.norm(X[0]-expected,axis=1).max());assert err<c['replay_tol_m'] and np.array_equal(X[0][:len(P)],Z[0]) and np.array_equal(X[1],q['T']) and np.array_equal(X[2],Z[2][parent]);assert mapped_self(ss,parent)==ss0,('self',st,mapped_self(ss,parent)-ss0);assert all({(int(parent[i]),j)for i,j in cc[n]}==cc0[n]for n in cc),('mapped contact',st)
  R.witness_equal(w0,w,parent,c['replay_tol_m']);R.witness_equal(b0,b,parent,c['replay_tol_m']);ar,nn=A.geom(X[0],X[1]);ar0,nn0=A.geom(Z[0],Z[1]);area=np.bincount(parent,weights=ar,minlength=len(ar0))/ar0;assert np.max(abs(area-1))<2e-5 and (nn*nn0[parent]).sum(1).min()>.99999
  reports.append({'state':st,'world_replay_m':err,'parent_area_max_error':float(max(abs(area-1))),'self_pairs':len(ss),'external_pairs':sum(len(v)for v in cc.values()),'oral_tip_rays':len(w),'basal_rays':len(b)})
 setstate(o,save,{});assert all(np.array_equal(x,y)for n,z in others.items()for x,y in zip(z,R.native(scene.objects[n],True)))
 assert not o.data.has_custom_normals
 # No groom triangle changes: every attachment row is one unsplit original parent.
 assert np.array_equal(q['T'][meta['host_parents']],T[meta['host_parents']]);mapping={'parent':parent.tolist(),'new_triangles':q['T'].tolist(),'new_vertex_weights':{str(len(P)+i):[[int(x),.5],[int(y),.5]]for i,(x,y)in enumerate(q['mids'])},'new_loop_parent_weights':q['bary'].tolist(),'mids':q['mids'].tolist(),'ordered_edges':ee.tolist(),'locked_parent_ids':lock.tolist(),**meta}
 np.savez_compressed(c['map_npz'],P=q['P'],T=q['T'],parent=parent,mids=q['mids'],bary=q['bary'],locked_parents=lock,ordered_edges=ee)
 Path(c['map_json']).write_text(json.dumps(mapping,indent=2));return {'decision':'PASS','counts':[len(P),len(T),len(q['P']),len(q['T'])],'split_edge_count':len(q['mids']),'split_parent_count':len(q['split']),'locked_parents':len(lock),'reports':reports,'mapping':'explicit old parent bary, old hosts identity','normal_mode':'native automatic'}
