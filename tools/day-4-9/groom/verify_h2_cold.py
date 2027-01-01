"""Cold selected scalp payload and all inherited static key combinations. Direct actual changed-region max-radius test. Native physical certificate transfers only from exact same saved curve/mesh hashes. No file edits or re-save."""
import bpy,numpy as np,sys,json,argparse
from pathlib import Path
w=Path(__file__).resolve().parent;sys.path.insert(0,str(w))
from d49_flow_hair import _read,native,sha,digest,choose,ROLES,FACE,Carrier,native_marks
from d32_aperture_groom_probe import mesh
from d44_style_static_guard import boxes,ids
from d33_facial_groom import Surface
from mathutils import Vector
p=argparse.ArgumentParser()
for v in ('expected-sha','payload','payload-sha','manifest','manifest-sha','build-report','build-report-sha','out'):p.add_argument('--'+v,required=True)
p.add_argument('--scene',required=True,type=int);p.add_argument('--prefix',required=True);p.add_argument('--archive-scene',required=True,type=int);p.add_argument('--archive-prefix',required=True);p.add_argument('--pigment',action='store_true');p.add_argument('--relief-key',required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath);assert digest(src)==a.expected_sha and digest(a.payload)==a.payload_sha and digest(a.manifest)==a.manifest_sha and digest(a.build_report)==a.build_report_sha and not Path(a.out).exists()
m=json.loads(Path(a.manifest).read_text());z=np.load(a.payload,allow_pickle=False);build=json.loads(Path(a.build_report).read_text());assert build['decision']=='PASS'
p0=a.archive_prefix;p1=a.prefix;old=next(s for s in bpy.data.scenes if s.name.startswith(f'{a.archive_scene:02d} |'));new=next(s for s in bpy.data.scenes if s.name.startswith(f'{a.scene:02d} |'))
def get(s,p,k):return s.objects[p+' | '+k]
L=('Scalp','Brows','Lashes')
def payload(s,p):
 choose(s);return{k:_read(get(s,p,k+' • strand groom'))for k in L}
def marks(s,p):
 choose(s);return{k:([(x.link,x.material.name if x.material else None)for x in get(s,p,k+' • strand groom').material_slots],sha(np.asarray(get(s,p,k+' • strand groom').matrix_world,dtype='<f8')))for k in L}
def nativegeo(s,p):
 choose(s);return{k:mesh(get(s,p,k))for k in ROLES if p+' | '+k in s.objects}
def rootcheck(k,P,F,S):
 sg=[];lost=[]
 for i,p in enumerate(P):
  if k=='Scalp':
   x,*_=S.sign(p[0]);sg.append(x*1000)
   if not S.hit(p[0],p[1]):lost.append(i)
  else:
   v=Vector(p[0]);h,n,_,_=F.nearest(v);n=n if n.y<=0 else -n;sg.append((v-h).dot(n)*1000)
   if not F.axis(p[0],p[1]):lost.append(i)
 d=np.array(sg);bad=np.flatnonzero((d>.10)|(d<-1.))if k=='Scalp'else np.flatnonzero(d>=0)
 return {'root_signed_mm':[float(d.min()),float(d.max())],'lost_exit':len(lost),'bad_roots':len(bad)}
def swept(P,R,BB,E,X):
 K=P.shape[1]-1;I=ids(P,R,BB);axis=[];cap=[]
 for ii in I:
  i,j=divmod(int(ii),K);b,c=P[i,j:j+2];rad=float(max(R[i,j:j+2]));C=X if j else E
  if C.hit(b,c):axis.append([i,j])
  if not C.capsule(b,c,rad):cap.append([i,j])
 return {'segments':int(len(I)),'axis':len(axis),'capsule':len(cap),'axis_examples':axis[:12],'capsule_examples':cap[:12]}
b=payload(old,p0);bm=marks(old,p0);c=payload(new,p1);cm=marks(new,p1)
for k in L:
 P,R,N,A=b[k];Q,S,H,B=c[k]
 assert np.array_equal(N,H)and np.array_equal(R,S)and bm[k][1]==cm[k][1]
 if k!='Scalp':
  assert bm[k]==cm[k]and np.array_equal(P,Q)and set(A)==set(B)and all(np.array_equal(A[x],B[x])for x in A)
 else:
  assert sha(P)==m['old']['position']and sha(Q)==m['new_position_sha']and sha(R)==m['new_radius_sha']and np.array_equal(Q,z['positions'])and np.array_equal(R,z['radii'])and np.array_equal(P[:,:3],Q[:,:3])and all(np.array_equal(A[x],B[x])for x in A if x!='position')
  assert set(B)==set(A)|({'d49_flow_tone'}if a.pigment else set())
  if a.pigment:assert sha(B['d49_flow_tone'][:,0])==m['tone_sha']
  else:assert bm[k]==cm[k]
print('D49_COLD_ARRAY_CUSTODY_PASS',flush=True)
choose(new);S,E,X,roles=native_marks(new,p1)
assert X.marks==build['carrier_mesh_hashes'],'Full selected actual carrier does not match independently verified geometry'
N='D36 | Neutral tissue continuity';P='D36 | Gentle purse • static pose';A1=a.relief_key;K=get(new,p1,FACE).data.shape_keys.key_blocks;keep=tuple(K[k].value for k in (N,P,A1));base=nativegeo(new,p1)
# Actual selected source archive confirmed native mesh bytes (name-independent).
bo=nativegeo(old,p0);assert bo.keys()==base.keys()and all(all(np.array_equal(x,y)for x,y in zip(bo[k],base[k]))for k in bo)
rows=[]
for rel in (0.,.5,1.):
 for n in (0.,.5,1.):
  for q in (0.,.5,1.):
   K[N].value=n;K[P].value=q;K[A1].value=rel;choose(new);actual=nativegeo(new,p1)
   host=[]
   for k in L:
    H=c[k][3];idx=np.unique(H['d33_attach_triangle'][:,0]);assert (k!='Scalp' or 'd33_attach_owner' in H) and not np.any(H.get('d33_attach_owner',np.zeros(len(c[k][0]),np.int32)))
    x,t=base[FACE];y,u=actual[FACE];assert np.array_equal(t[idx],u[idx])and np.array_equal(x[t[idx]],y[u[idx]])
    if k=='Scalp':assert np.array_equal(idx,z['host_ids'])and np.array_equal(u[idx],z['host_rows'])and np.array_equal(y[u[idx]],z['host_coords'])
    host.extend(idx.tolist())
   BB,changed=boxes(base,actual);S,E,X,roles=native_marks(new,p1);F=Surface([get(new,p1,FACE)]);res={}
   for k in L:
    P0,R0=c[k][:2];v=rootcheck(k,P0,F,S);sw=swept(P0,R0,BB,E,X);res[k]={**v,**sw}
    assert not any(res[k][j]for j in ('bad_roots','lost_exit','axis','capsule')),('D49_COLD_PHYSICAL_HOLD',rel,n,q,k,res[k])
   rr={'N1':n,'purse':q,'relief':rel,'actual_unique_ordered_hosts':len(set(host)),'changed_triangles':changed,'groom':res};rows.append(rr);print('D49_COLD_STATE',rel,n,q,{k:[v['bad_roots'],v['lost_exit'],v['segments'],v['axis'],v['capsule']]for k,v in res.items()},flush=True)
for k,v in zip((N,P,A1),keep):K[k].value=v
choose(new);assert digest(src)==a.expected_sha
out={'decision':'PASS','input_sha':a.expected_sha,'old_payload_actual_archive_exact':True,'new_selected_certificate_exact_native':True,'all_states':rows,'pigment':a.pigment,'limits':'Static control polylines, actual max-radius changed-region proof; not dynamics. Fixed neutral opaque and rear coverage carry only from exact saved selected geometry/curve hashes.'}
Path(a.out).write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n');print('D49_COLD_PASS',len(rows),flush=True)
