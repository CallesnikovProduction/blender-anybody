"""Read-only dependent groom proof against a single active ocular envelope.
Exact frozen native scalp controls replayed in memory; no hidden retired eye
record used in active physical or direct ray classification. Identity and
actual shader radiance are separate from these static geometric guards."""
import bpy,numpy as np,sys,json,argparse
from pathlib import Path
w=Path(__file__).resolve().parent;sys.path.insert(0,str(w))
from d49_flow_hair import _read,sha,digest,choose,ROLES,FACE,Carrier,native,contacts
from d32_aperture_groom_probe import mesh,coverage
from d48_facial_flow import opacity_context,signed_clear
from d39_lash_transport import _probe
from d33_facial_groom import Surface
from d44_style_static_guard import ids
from mathutils import Vector
from mathutils.bvhtree import BVHTree
p=argparse.ArgumentParser()
for v in ('expected-sha','payload','payload-sha','manifest','manifest-sha','source-native','source-native-sha','source-states','source-states-sha','out'):p.add_argument('--'+v,required=True)
p.add_argument('--scene',required=True,type=int);p.add_argument('--prefix',required=True);p.add_argument('--archive-scene',required=True,type=int);p.add_argument('--archive-prefix',required=True);p.add_argument('--relief-key',required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath);assert digest(src)==a.expected_sha and digest(a.payload)==a.payload_sha and digest(a.manifest)==a.manifest_sha and not Path(a.out).exists()
m=json.loads(Path(a.manifest).read_text());z=np.load(a.payload,allow_pickle=False);assert m['payload_sha']==a.payload_sha
assert digest(a.source_native)==a.source_native_sha and digest(a.source_states)==a.source_states_sha
export=np.load(a.source_native,allow_pickle=False);state_list=json.loads(Path(a.source_states).read_text())['states']
q=a.prefix;q0=a.archive_prefix;s=next(x for x in bpy.data.scenes if x.name.startswith(f'{a.scene:02d} |'));old=next(x for x in bpy.data.scenes if x.name.startswith(f'{a.archive_scene:02d} |'))
L=('Scalp','Brows','Lashes');N='D36 | Neutral tissue continuity';P='D36 | Gentle purse • static pose';A1=a.relief_key
def get(s,p,k):return s.objects[p+' | '+k]
def groom(s,p):
 choose(s);return{k:_read(get(s,p,k+' • strand groom'))for k in L}
def skin_roles(s,p):return tuple(k for k in ROLES[:5]if p+' | '+k in s.objects)
def skin_geo(s,p):
 choose(s);return{k:mesh(get(s,p,k))for k in skin_roles(s,p)}
def active_shell_geo(s,p):
 choose(s);return {k:mesh(get(s,p,k))for k in ('Ocular outer envelope R','Ocular outer envelope L')}
def same(a,b):return a.keys()==b.keys()and all(all(np.array_equal(x,y)for x,y in zip(a[k],b[k]))for k in a)
def seed_state(sc,pr,n,p,a):
 K=get(sc,pr,FACE).data.shape_keys.key_blocks;K[N].value=n;K[P].value=p;K[A1].value=a;choose(sc)
def active_context(s,prefix,old_context):
 choose(s);V=[];T=[];F=[]
 for k in skin_roles(s,prefix):
  v,t=mesh(get(s,prefix,k));T.extend(t+len(V));V.extend(v);F.extend([None]*len(t))
 for side in 'RL':
  o=get(s,prefix,'Ocular outer envelope '+side);assert not o.hide_render and not o.hide_viewport
  v,t=mesh(o);d=o.data;d.calc_loop_triangles();slot=[d.polygons[j.polygon_index].material_index for j in d.loop_triangles];assert set(slot)=={0,1}
  A=[]
  for field in ('EyeCoord','IrisRadius','PupilRadius','Anterior'):
   attr=d.attributes['D41_'+field];x=np.empty((len(v),3)if field=='EyeCoord'else len(v),np.float32);attr.data.foreach_get('vector'if field=='EyeCoord'else'value',x.ravel());A.append(x)
  T.extend(t+len(V));V.extend(v);F.extend([(side,tuple(int(i)for i in tri),A)for tri in t])
 V=np.asarray(V);T=np.asarray(T);tree=BVHTree.FromPolygons(V,T,all_triangles=True);rows=[]
 for az,el,side,B,g,_,_ in old_context:
  r,u,d=B.T;D=Vector(-d);front=float(np.max(V@d)+.05);base=Vector(d*front);lo=np.asarray(g['origin_xy']);H,W=g['ny'],g['nx'];step=g['step'];depth=np.full((H,W),-np.inf);m=np.zeros((H,W),np.int8)
  for j in range(H):
   row=base+Vector(u*(lo[1]+j*step))
   for i in range(W):
    h,_,ix,_=tree.ray_cast(row+Vector(r*(lo[0]+i*step)),D,1.)
    if h is None or F[ix] is None or F[ix][0]!=side:continue
    _s,tri,fields=F[ix];vv=V[T[ix]];a,b=vv[1]-vv[0],vv[2]-vv[0];p=np.asarray(h)-vv[0];aa=a@a;ab=a@b;bb=b@b;ap=a@p;bp=b@p;den=aa*bb-ab*ab
    if den<=1e-26:continue
    w1=(bb*ap-ab*bp)/den;w2=(aa*bp-ab*ap)/den;w=np.array([1-w1-w2,w1,w2]);Q,I,P,an=[w@x[list(tri)]for x in fields];rad=np.linalg.norm(Q);m[j,i]=3 if an>.5 and rad<=P+.00010 else (2 if an>.5 and rad<=I+.00010 else 1);depth[j,i]=np.asarray(h)@d
  rows.append((az,el,side,B,g,m,depth));print('D49_ACTIVE_GRID',az,el,side,int((m>0).sum()),int((m>=2).sum()),int((m==3).sum()),flush=True)
 return rows
# Actual archived predecessor groom and current native T0 old payload exact,
# with private H2 selected P/R attached to actual unchanged face indices.
b=groom(old,q0);now=groom(s,q);forbidden=('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle')
for k in L:
 x,r,n,A=b[k];y,t,j,B=now[k];assert np.array_equal(x,y)and np.array_equal(r,t)and np.array_equal(n,j)and set(A)==set(B)and all(np.array_equal(A[v],B[v])for v in A),('T0 native layer changed',k)
 for pfx,sc in ((q0,old),(q,s)):
  o=get(sc,pfx,k+' • strand groom');assert not o.modifiers and not o.animation_data and o.data.surface is None
new={k:now[k][:2]for k in L};oldg={k:b[k][:2]for k in L};Q=z['positions'];R=z['radii'];assert sha(now['Scalp'][0])==m['old']['position']and sha(Q)==m['new_position_sha']and sha(R)==m['new_radius_sha']and np.array_equal(Q[:,:3],now['Scalp'][0][:,:3])and np.array_equal(R,now['Scalp'][1])
new['Scalp']=(Q,R)
K0=get(old,q0,FACE).data.shape_keys.key_blocks;K=get(s,q,FACE).data.shape_keys.key_blocks
keep0=tuple(K0[k].value for k in (N,P,A1));keep=tuple(K[k].value for k in (N,P,A1));seed_state(old,q0,1.,0.,0.);seed_state(s,q,1.,0.,0.)
actual=skin_geo(s,q);base=skin_geo(old,q0);assert same(actual,base),('Actual selected skin differs',[(k,actual[k][0].shape,base[k][0].shape,float(np.max(abs(actual[k][0]-base[k][0])))if actual[k][0].shape==base[k][0].shape else None)for k in actual if not all(np.array_equal(x,y)for x,y in zip(actual[k],base[k]))]);eye=active_shell_geo(s,q)
# Root-authorized immutable actual old native export matches independently
# reopened selected archive. Reuse its exact per-state evaluated arrays rather
# than rebuilding the whole archived dependency graph 27 times.
for k,(v,t) in base.items():assert np.array_equal(v,export[k+'__P'])and np.array_equal(t,export[k+'__T'])
state_ids={(v[N],v[P],v[A1]):i for i,v in enumerate(state_list)if all(k in v for k in (N,P,A1))}
for role in ('Scleral volume','Corneal shell'):
 for side in 'RL':assert get(s,q,role+' '+side).hide_render
choose(s);F=Surface([get(s,q,FACE)]);S=Carrier([get(s,q,k)for k in skin_roles(s,q)]);E=Carrier([get(s,q,'Ocular outer envelope '+side)for side in 'RL']);X=Carrier([get(s,q,k)for k in skin_roles(s,q)]+[get(s,q,'Ocular outer envelope '+side)for side in 'RL'])
# Full actual B2/L3 against active exterior, no old internal roles.
physical={}
for k in ('Brows','Lashes'):
 v,r=new[k];f=_probe(v,r,F,S,E);physical[k]={'root_signed_mm':list(f['root_signed_mm']),'lost':len(f['lost']),'axis':len(f['axis']),'capsule':len(f['cap']),'minimum_skin_sampled_mm':f['min_skin_mm'],'minimum_active_eye_sampled_mm':f['min_eye_mm']}
 assert not(f['lost']or f['axis']or f['cap'])and f['root_signed_mm'][1]<0 and all(signed_clear(F,p)for p in v),('ACTIVE_EYE_DEPENDENT_HOLD',k,physical[k])
# Exact old skin certificate transfers only from identical actual mesh. For
# new active eye, directly identify every maximum-radius scalp segment which
# can reach the exterior, and test actual axis and capsule; no proximity guess.
BB=[(v[t].min(1),v[t].max(1))for v,t in eye.values()];I=ids(Q,R,BB);axis=[];cap=[];Kseg=Q.shape[1]-1
for ii in I:
 i,j=divmod(int(ii),Kseg);a0,b0=Q[i,j:j+2];rad=float(max(R[i,j:j+2]))
 if E.hit(a0,b0):axis.append([i,j])
 if not E.capsule(a0,b0,rad):cap.append([i,j])
assert not axis and not cap
physical['Scalp']={'active_eye_swept_segments':int(len(I)),'axis':len(axis),'capsule':len(cap),'skin_mesh_exact_source':True}
print('D49_ACTIVE_FULL_PHYSICAL',physical,flush=True)
# All old optional states: exact old and T0 actual skin carrier geometry, and
# no active exterior pose movement. Thus the independently checked H2 skin
# root/shaft certificate and selected active-eye proof apply at every state.
states=[]
for a1 in (0.,.5,1.):
 for n in (0.,.5,1.):
  for p0 in (0.,.5,1.):
   idx=state_ids[(n,p0,a1)];prior={k:(export[k+'__state_'+str(idx)+'__P']if k==FACE else v,t)for k,(v,t)in base.items()}
   seed_state(s,q,n,p0,a1);here=skin_geo(s,q);assert same(prior,here)and same(eye,active_shell_geo(s,q))
   x,t=here[FACE];hosts=[]
   for k in L:
    H=now[k][3];i=np.unique(H['d33_attach_triangle'][:,0]);assert not np.any(H.get('d33_attach_owner',np.zeros(len(now[k][0]),np.int32)));hosts.extend(i.tolist())
    v,u=actual[FACE];assert np.array_equal(t[i],u[i])and np.array_equal(x[t[i]],v[u[i]])
    if k=='Scalp':assert np.array_equal(i,z['host_ids'])and np.array_equal(t[i],z['host_rows'])and np.array_equal(x[t[i]],z['host_coords'])
   states.append({'N1':n,'purse':p0,'relief':a1,'unchanged_skin_world_mesh':True,'unchanged_active_eye_world_mesh':True,'actual_ordered_hosts':len(set(hosts))})
   print('D49_ACTIVE_STATE',a1,n,p0,len(set(hosts)),flush=True)
seed_state(old,q0,*keep0);seed_state(s,q,*keep);old_ctx=opacity_context(old,q0);cur_ctx=active_context(s,q,old_ctx);op=[]
for prior,cur in zip(old_ctx,cur_ctx):
 az,el,side,B,g,oldm,oldd=prior;_,_,_,_,_,m,d=cur
 vis=m>0;ip=m>=2;pup=m==3;ou=np.zeros_like(vis);nu=np.zeros_like(vis);detail={}
 for k in L:
  _,ab,_=coverage(oldg[k],B,g,d,d,vis,vis);_,bc,_=coverage(new[k],B,g,d,d,vis,vis);ou|=ab;nu|=bc
  detail[k]={'old_new_same_active_ap':[int((ab&vis).sum()),int((bc&vis).sum())],'added_ap':int((bc&~ab&vis).sum()),'added_IP':int((bc&~ab&ip).sum()),'new_pupil':int((bc&pup).sum())}
  assert not detail[k]['new_pupil']
  if k=='Scalp':assert not detail[k]['added_ap']and not detail[k]['added_IP']
 rr={'view':[az,el,side],'old_to_active_first_hit_label_delta':int(np.count_nonzero(oldm!=m)),'old_to_active_aperture':[int((oldm>0).sum()),int(vis.sum())],'same_active_union_added_ap':int((nu&~ou&vis).sum()),'same_active_union_added_IP':int((nu&~ou&ip).sum()),'new_union_pupil':int((nu&pup).sum()),'layers':detail}
 assert not(rr['same_active_union_added_ap']or rr['same_active_union_added_IP']or rr['new_union_pupil']);op.append(rr);print('D49_ACTIVE_OPAQUE',rr,flush=True)
assert digest(src)==a.expected_sha and digest(a.source_native)==a.source_native_sha and digest(a.source_states)==a.source_states_sha
Path(a.out).write_text(json.dumps({'decision':'PASS','input_sha':a.expected_sha,'payload_sha':a.payload_sha,'source_native_sha':a.source_native_sha,'source_states_sha':a.source_states_sha,'all_states':states,'selected_physical':physical,'active_opaque':op,'limits':'Independent actual single active ocular exterior and exact frozen H2 payload in memory. Skin physical exact inherits H2 cold old-poses witness. Static native control polyline/max-radius; no dynamics, radiance or identity claim.'},indent=2)+'\n');print('D49_ACTIVE_GROOM_PASS',len(states),len(op),flush=True)
