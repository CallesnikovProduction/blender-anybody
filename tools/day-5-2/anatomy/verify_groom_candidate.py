"""Independent cold candidate certificate against unchanged actual anatomy,
true active exterior only and the exact compatible native pose union.
No scene save, no geometry/hair modification, no hidden diagnostic collisions.
"""
import sys,argparse,json,math,hashlib
from pathlib import Path
import bpy,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from scalp_domain import (F,SKIN,EYES,LAYERS,CROWN,choose,findscene,obj,readmesh,readgroom,digest,sha,root_replay,check_union,full_physical,candidate_segments,Clearance)
def data_fingerprint(o):
 d=o.data;raw=np.array([tuple(v.co)for v in d.vertices],dtype='<f8');E=np.array([tuple(e.vertices)for e in d.edges],dtype='<i4');loop=np.array([(l.vertex_index,l.edge_index)for l in d.loops],dtype='<i4');face=np.array([p.material_index for p in d.polygons],dtype='<i4');keys={}
 if d.shape_keys:
  for k in d.shape_keys.key_blocks:
   keys[k.name]={'coord':sha(np.array([tuple(p.co)for p in k.data],dtype='<f8')),'relative':k.relative_key.name,'value':float(k.value),'range':[float(k.slider_min),float(k.slider_max)],'mute':k.mute,'vg':k.vertex_group,'interp':k.interpolation}
 attr={}
 for a in d.attributes:
  if a.data_type not in ('FLOAT','FLOAT_VECTOR','FLOAT2','INT','BOOLEAN','FLOAT_COLOR','BYTE_COLOR'):continue
  k={'FLOAT':'value','FLOAT_VECTOR':'vector','FLOAT2':'vector','INT':'value','BOOLEAN':'value','FLOAT_COLOR':'color','BYTE_COLOR':'color'}[a.data_type];v=np.asarray([getattr(x,k)for x in a.data]);attr[a.name]=[a.data_type,a.domain,sha(v)]
 vg=[[(g.group,g.weight)for g in v.groups]for v in d.vertices]
 uv={u.name:sha(np.array([tuple(q.uv)for q in u.data],dtype='<f8'))for u in d.uv_layers}
 return {'raw':sha(raw),'edges':sha(E),'loops':sha(loop),'faces':sha(face),'keys':keys,'attrs':attr,'uv':uv,'groups':vg,'group_names':[g.name for g in o.vertex_groups],'matrix':np.asarray(o.matrix_world).tolist(),'hide_render':o.hide_render,'hide_viewport':o.hide_viewport,'native_custom_normals':d.has_custom_normals,'material_slots':[(x.link,x.material.name if x.material else None)for x in o.material_slots],'fallback':[(x.name if x else None)for x in d.materials]}
def snapshot(scene_number,prefix,states):
 s=findscene(scene_number);choose(s);o=obj(s,prefix,F);K=o.data.shape_keys.key_blocks;keep={k.name:float(k.value)for k in K if k.name!='Basis'};assert keep[CROWN]==1.
 stateP=[];base={k:readmesh(obj(s,prefix,k))for k in SKIN+EYES};native={k:data_fingerprint(obj(s,prefix,k))for k in SKIN+EYES}
 for st in states:
  for n,v in keep.items():K[n].value=st.get(n,v)
  choose(s);here=readmesh(o);assert np.array_equal(here[1],base[F][1])and np.array_equal(here[2],base[F][2]);stateP.append(here[0])
  for k in SKIN[1:]+EYES:assert all(np.array_equal(x,y)for x,y in zip(readmesh(obj(s,prefix,k)),base[k]))
 for n,v in keep.items():K[n].value=v
 choose(s)
 g={k:readgroom(obj(s,prefix,k+' • strand groom'))for k in LAYERS}
 mats={k: [(x.link,x.material.name if x.material else None)for x in obj(s,prefix,k+' • strand groom').material_slots]for k in LAYERS}
 return s,base,native,np.asarray(stateP),g,mats
def main():
 p=argparse.ArgumentParser()
 for k in ('baseline-sha','candidate','candidate-sha','states','domain','domain-sha','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--scene',type=int,required=True);p.add_argument('--prefix',required=True)
 p.add_argument('--allow-scalp-material',action='store_true');c=p.parse_args(sys.argv[sys.argv.index('--')+1:]);oldpath=Path(bpy.data.filepath);assert digest(oldpath)==c.baseline_sha and digest(c.candidate)==c.candidate_sha and digest(c.domain)==c.domain_sha
 st=json.load(open(c.states))['states'];dom=np.load(c.domain);s,b,n,a,g,m=snapshot(c.scene,c.prefix,st)
 assert np.array_equal(a,dom['states_P'])and np.array_equal(b[F][0],dom['face_P'])and np.array_equal(b[F][1],dom['face_T'])
 bpy.ops.wm.open_mainfile(filepath=str(Path(c.candidate).resolve()),load_ui=True,use_scripts=False)
 s1,b1,n1,a1,g1,m1=snapshot(c.scene,c.prefix,st)
 assert n1==n and np.array_equal(a1,a) and all(all(np.array_equal(x,y)for x,y in zip(b[k],b1[k]))for k in b), 'actual anatomy drift'
 for k in LAYERS:
  P,R,N,A=g[k];Q,S,M,B=g1[k];assert np.array_equal(R,S)and np.array_equal(N,M)and A.keys()==B.keys()and all(np.array_equal(A[z],B[z])for z in A),('curve native payload metadata drift',k)
  if k=='Scalp':assert np.array_equal(P[:,:3],Q[:,:3])
  else:assert np.array_equal(P,Q)
  if k!='Scalp' or not c.allow_scalp_material:assert m[k]==m1[k]
 P,R,N,A=g['Scalp'];Q,S,M,B=g1['Scalp'];assert np.array_equal(P,dom['scalp_P'])and np.array_equal(R,dom['scalp_R'])
 # Exactly preserve each individual native length, attachment frame, radius
 # and proximal controls. No dynamic interpolation across untethered D33.
 arc=lambda x:np.linalg.norm(np.diff(x.astype(np.float64),axis=1),axis=2).sum(1)
 ar=float(np.max(abs(arc(P)-arc(Q)))*1000);assert ar<.001
 ids,rr=root_replay(Q,A,b1[F][0],b1[F][1]);assert np.array_equal(ids,dom['scalp_hosts'])and rr['root_local_frame_replay_max_mm']<.001
 qq=full_physical(Q,R,dom['skin_triangles'],dom['active_eye_triangles']);uu=check_union(Q,R,dom['changed_triangles'])
 q=dom['changed_triangles']
 if len(q):I=candidate_segments(Q[:,:2],R[:,:2],q,False);X=Clearance(q);prox=sum(X.hit(Q[i,0],Q[i,1])for i in I)
 else:I=[];prox=0
 ok=not(any(qq[k]for k in ('bad_roots','lost_exit','root_eye','axis','capsule'))or uu['axis']or uu['capsule']or prox)
 result={'decision':'PASS'if ok else'HOLD','source_sha':c.baseline_sha,'candidate_sha':c.candidate_sha,'domain_sha':c.domain_sha,'actual_all_states_anatomy_exact':len(st),'compatible_states':len(dom['compatible_states']),'old_static_crown_historical_unbound_preserved':True,'native_geometry_keys_attributes_exact':True,'root':rr,'changed_scalp_curves':int(np.any(P!=Q,axis=(1,2)).sum()),'first3_radii_all_attrs_B2_L3_exact':True,'arc_error_mm':ar,'max_motion_mm':float(np.linalg.norm(Q-P,axis=2).max()*1000),'selected_full_physical':qq,'compatible_changed_state_union':uu,'proximal_swept_candidates':len(I),'proximal_new_hits':prox,'scope':'Independent actual static scalp clearance; no assertion of dynamics, facial appearance or ray radiance.'}
 assert digest(oldpath)==c.baseline_sha and digest(c.candidate)==c.candidate_sha
 Path(c.out).write_text(json.dumps(result,indent=2)+'\n');print('COLD_GROOM',result,flush=True)
if __name__=='__main__':main()
