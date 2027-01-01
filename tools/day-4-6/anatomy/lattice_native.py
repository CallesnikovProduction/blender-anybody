import bpy,numpy as np,itertools,sys,json,collections
from pathlib import Path
from mathutils import Matrix,Vector
from lattice_fit import field,eye_weights

def pseg(q,a,b):
 u=b-a;t=np.clip(np.dot(q-a,u)/np.dot(u,u),0.,1.);return np.linalg.norm(q-(a+t*u))
def bary(q,t):
 a,b,c=t;u=b-a;v=c-a;w=q-a;uv=u@v;uu=u@u;vv=v@v;den=uu*vv-uv*uv;return ((w@u)*vv-(w@v)*uv)/den,((w@v)*uu-(w@u)*uv)/den
def ptri(q,t):
 a,b,c=t;n=np.cross(b-a,c-a);n/=np.linalg.norm(n);d=(q-a)@n;x,y=bary(q-n*d,t)
 if x>=-1.e-10 and y>=-1.e-10 and x+y<=1+1.e-10:return abs(d)
 return min(pseg(q,a,b),pseg(q,b,c),pseg(q,c,a))
def segseg(a,b,c,d):
 u=b-a;v=d-c;w=a-c;uu=u@u;vv=v@v;uv=u@v;uw=u@w;vw=v@w;den=uu*vv-uv*uv;m=min(pseg(a,c,d),pseg(b,c,d),pseg(c,a,b),pseg(d,a,b))
 if den>1.e-30*max(1.,uu*vv):
  x=(uv*vw-vv*uw)/den;y=(uu*vw-uv*uw)/den
  if 0<=x<=1 and 0<=y<=1:m=min(m,np.linalg.norm(a+x*u-(c+y*v)))
 return m
def cross(a,b,t):
 x,y,z=t;n=np.cross(y-x,z-x);n/=np.linalg.norm(n);da=(a-x)@n;db=(b-x)@n
 if da*db>0 or abs(da-db)<1.e-24:return False
 r=da/(da-db)
 if r<0 or r>1:return False
 u,v=bary(a+(b-a)*r,t);return u>=-1.e-10 and v>=-1.e-10 and u+v<=1+1.e-10
def tri_gap(A,B):
 EA=list(zip(A,np.roll(A,-1,axis=0)));EB=list(zip(B,np.roll(B,-1,axis=0)))
 if any(cross(a,b,B)for a,b in EA)or any(cross(a,b,A)for a,b in EB):return 0.
 return min([ptri(q,B)for q in A]+[ptri(q,A)for q in B]+[segseg(a,b,c,d)for a,b in EA for c,d in EB])
def robust_pairs(P,T,Q,U,pairs,eps):
 if not pairs:return set()
 ij=np.asarray(sorted(pairs),int);A=P[T[ij[:,0]]];B=Q[U[ij[:,1]]];na=np.cross(A[:,1]-A[:,0],A[:,2]-A[:,0]);nb=np.cross(B[:,1]-B[:,0],B[:,2]-B[:,0]);na/=np.linalg.norm(na,axis=1)[:,None];nb/=np.linalg.norm(nb,axis=1)[:,None];da=np.einsum('fkj,fj->fk',A-B[:,0,None,:],nb);db=np.einsum('fkj,fj->fk',B-A[:,0,None,:],na);ok=(da.min(1)<-eps)&(da.max(1)>eps)&(db.min(1)<-eps)&(db.max(1)>eps);return set(map(tuple,ij[ok]))
def normal_transport(P,N,displacement,h):
 J=np.tile(np.eye(3),(len(P),1,1))
 for k in range(3):
  e=np.eye(3)[k]*h;J[:,:,k]+=(displacement(P+e)-displacement(P-e))/(2*h)
 q=np.linalg.solve(np.swapaxes(J,-1,-2),N[...,None])[...,0];q/=np.linalg.norm(q,axis=1)[:,None];return q,J
def seam_normals(T,N,ids):
 a=[]
 for i in ids:
  q=N[T==i].mean(0);a.append(q/np.linalg.norm(q))
 return np.asarray(a)
def angles(a,b):return np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',a,b),-1,1)))
def arrkey(o):return {k.name:np.asarray([tuple(v.co)for v in k.data])for k in o.data.shape_keys.key_blocks}
def payload(o,R):
 return ({a.name:(a.data_type,a.domain,R.attrvals(a)[1])for a in o.data.attributes if not a.name.startswith('.')and a.name!='position'and a.data_type in ('FLOAT','FLOAT_VECTOR','BYTE_COLOR','FLOAT_COLOR','INT','BOOLEAN','FLOAT2')},{u.name:np.asarray([tuple(v.uv)for v in u.data])for u in o.data.uv_layers},np.asarray([tuple(e.vertices)for e in o.data.edges]),np.asarray([(l.vertex_index,l.edge_index)for l in o.data.loops]),[(s.link,s.material)for s in o.material_slots],list(o.data.materials),[[(g.group,g.weight)for g in v.groups]for v in o.data.vertices])
def exact(a,b):
 if isinstance(a,np.ndarray):assert np.array_equal(a,b)
 elif isinstance(a,dict):
  assert a.keys()==b.keys()
  for k in a:exact(a[k],b[k])
 elif isinstance(a,(list,tuple)):
  assert len(a)==len(b)
  for x,y in zip(a,b):exact(x,y)
 else:assert a==b

def apply_lattice(scene,prefix,config):
 c=config;sys.path.insert(0,str(Path(c['d44_helper'])));from apply_craniofacial import _helpers,quality,sha
 R=_helpers(c);bpy.context.window.scene=scene;bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study'];bpy.context.view_layer.update();fc=json.loads(Path(c['lattice_config']).read_text());ar=np.load(c['native_path']);fit=np.load(c['field_path']);assert sha(c['native_path'])==c['native_sha256'] and sha(c['field_path'])==c['field_sha256'];C=fit['centers_mm'];bn=fit['basis_peak'];co=fit['coeff_mm']*c['trust_scale'];
 if not c.get('enable_eye_similarity',True):co[-1]=0.
 scale=1.+fc['max_eye_scale_fraction']*co[-1]/bn[-1];assert 1<=scale<=1.06
 D=lambda P:field(P,fc,C,bn,co);F,S=fc['carrier_roles'];obs={r:scene.objects[prefix+' | '+r]for r in (F,S)};orig={r:R.native(o,True)for r,o in obs.items()};se=ar['seam_pairs'];key0={r:arrkey(o)for r,o in obs.items()};raw={r:np.asarray([tuple(v.co)for v in o.data.vertices])for r,o in obs.items()};K={r:o.data.shape_keys.key_blocks for r,o in obs.items()};vals={r:{k.name:float(k.value)for k in q if k.name!='Basis'}for r,q in K.items()};meta={r:{k.name:(k.relative_key.name,k.slider_min,k.slider_max,k.interpolation,k.vertex_group,k.mute)for k in q}for r,q in K.items()};ai={r:o.active_shape_key_index for r,o in obs.items()};oldpay={r:payload(o,R)for r,o in obs.items()}
 for r,o in obs.items():assert o.data.users==1 and not o.modifiers and np.array_equal(np.asarray(o.matrix_world),np.eye(4)) and all(np.array_equal(a,b)for a,b in zip(orig[r][:3],[ar[r+'__P'],ar[r+'__T'],ar[r+'__M']]))
 assert not obs[F].data.has_custom_normals and obs[S].data.has_custom_normals
 eyes={k:[prefix+' | '+r+' '+k for r in c['ocular_roles']]for k in ('R','L')};en=sum(eyes.values(),[]);other={o.name:R.native(o,True)for o in scene.objects if o.type=='MESH' and o not in obs.values()};tr0={n:R.tree(a)for n,a in other.items()};local_eye={n:np.asarray([tuple(v.co)for v in scene.objects[n].data.vertices])for n in en};eyepay={n:payload(scene.objects[n],R)for n in en};oldop={(x,y):set(tr0[x].overlap(tr0[y]))for x,y in itertools.combinations(en,2)}
 states=json.loads(Path(c['states_path']).read_text())['states'];assert len(states)==c['expected_states'];
 def setstate(st):
  for r,q in K.items():
   for k,v in vals[r].items():q[k].value=st.get(k,v)
  bpy.context.view_layer.update()
 def snap(trees):
  a={r:R.native(o,True)for r,o in obs.items()};X={r:R.tree(v)for r,v in a.items()};ss={r:R.nonincident(X[r],a[r][1])for r in a};cc={(r,n):set(X[r].overlap(t))for r in a for n,t in trees.items()};cc[F,S]=set(X[F].overlap(X[S]));w=R.witnesses({F:a[F]},{F:X[F]},c);return a,ss,cc,w
 base=[];lash=scene.objects[prefix+' | Lashes • strand groom'];lh=np.asarray([v.value for v in lash.data.attributes['d33_attach_triangle'].data]);ls=np.asarray([v.value for v in lash.data.attributes['d33_side'].data]);TF=orig[F][1];ep=ar[F+'__E24'];eyeids=[set(ep[orig[F][0][ep,0]<0])|set(TF[lh[ls==0]].ravel()),set(ep[orig[F][0][ep,0]>0])|set(TF[lh[ls==1]].ravel())];hard={F:set(TF[orig[F][2]!=0].ravel()),S:set()}
 for st in states:
  setstate(st['state']);q=snap(tr0);base.append(q)
  for (r,n),p in q[2].items():
   ids=set(orig[r][1][np.asarray([i for i,j in p],int)].ravel())
   if n==S and r==F:
    hard[F]|=ids;hard[S]|=set(orig[S][1][np.asarray([j for i,j in p],int)].ravel())
   elif r==F and n in eyes['R']:eyeids[0]|=ids
   elif r==F and n in eyes['L']:eyeids[1]|=ids
   else:hard[r]|=ids
 hi={r:np.asarray(sorted(v),int)for r,v in hard.items()};ei=[np.asarray(sorted(v),int)for v in eyeids];assert not set(ei[0])&set(ei[1]) and not set(np.r_[*ei])&set(hi[F]);
 for old,_,_,_ in base:
  for r in (F,S):assert np.max(abs(D(old[r][0])[hi[r]]))<1.e-12
  for i,q in enumerate(ei):assert np.max(abs(D(old[F][0])[q]-(scale-1)*(old[F][0][q]-C[i]/1000.)))<1.e-11
 setstate({});oldraw_norm=np.asarray([tuple(x.vector)for x in obs[S].data.corner_normals]);loopids=np.asarray([l.vertex_index for l in obs[S].data.loops]);newraw_norm,J=normal_transport(raw[S][loopids],oldraw_norm,D,c['jacobian_step_m']);
 for r,o in obs.items():
  for k,v in key0[r].items():K[r][k].data.foreach_set('co',(v+D(v)).astype(np.float32).ravel())
  o.data.vertices.foreach_set('co',(raw[r]+D(raw[r])).astype(np.float32).ravel());o.data.update()
 obs[S].data.normals_split_custom_set(newraw_norm.tolist());obs[S].data.update()
 for i,k in enumerate(('R','L')):
  mat=Matrix.Translation(Vector(C[i]/1000.))@Matrix.Scale(scale,4)@Matrix.Translation(Vector(-C[i]/1000.))
  for n in eyes[k]:
   o=scene.objects[n];assert o.data.users==1 and not o.data.shape_keys and not o.modifiers and np.array_equal(np.asarray(o.matrix_world),np.eye(4));
   if scale!=1.:o.matrix_world=mat
 bpy.context.view_layer.update();other1={n:R.native(scene.objects[n],True)for n in other};tr1={n:R.tree(a)for n,a in other1.items()};oc=[];eps=c['ocular_epsilon_m']
 for n in other:
  if n not in en:assert all(np.array_equal(a,b)for a,b in zip(other[n],other1[n]))
 for i,k in enumerate(('R','L')):
  for n in eyes[k]:
   o=scene.objects[n];assert np.array_equal(np.asarray([tuple(v.co)for v in o.data.vertices]),local_eye[n]);exact(eyepay[n],payload(o,R));a,b=other[n],other1[n];assert np.array_equal(a[1],b[1])and np.array_equal(a[2],b[2]) and np.linalg.norm(b[0]-(C[i]/1000.+scale*(a[0]-C[i]/1000.)),axis=1).max()<c['eye_similarity_tol_m']
 for (x,y),p0 in oldop.items():
  p1=set(tr1[x].overlap(tr1[y]));side=0 if x in eyes['R'] and y in eyes['R']else(1 if x in eyes['L']and y in eyes['L']else -1)
  if side<0:assert p1==p0;continue
  a,b=other[x],other[y];A,B=other1[x],other1[y];cen=C[side]/1000.;pa=cen+(A[0]-cen)/scale;pb=cen+(B[0]-cen)/scale;assert np.array_equal(np.asarray(scene.objects[x].matrix_world),np.asarray(scene.objects[y].matrix_world));pn=set(R.tree((pa,A[1],A[2],None)).overlap(R.tree((pb,B[1],B[2],None))));pairs=p0|p1|pn;oldrob=robust_pairs(a[0],a[1],b[0],b[1],pairs,eps);newrob=robust_pairs(pa,A[1],pb,B[1],pairs,eps);assert oldrob==newrob,('same-union robust historical crossing change',x,y,len(newrob-oldrob),len(oldrob-newrob));maxgap=0.;maxspan=0.;maxextent=0.;crossing0=0;crossing1=0
  if not p0:assert not p1 and not pn,('new forbidden ocular crossing',x,y)
  for i,j in pairs:
   aa=a[0][a[1][i]];bb=b[0][b[1][j]];qq=pa[A[1][i]];rr=pb[B[1][j]];s0,l0=span_extent(aa,bb);s1,l1=span_extent(qq,rr);span_error=float(abs(s0-s1).max());le=float(abs(l0-l1));assert span_error<=eps and le<=eps;maxspan=max(maxspan,span_error);maxextent=max(maxextent,le);crossing0+=int(l0>eps);crossing1+=int(l1>eps)
  assert crossing0==crossing1
  for i,j in (p0^p1)|(p0^pn):
   g0=tri_gap(a[0][a[1][i]],b[0][b[1][j]]);g1=tri_gap(pa[A[1][i]],pb[B[1][j]]);maxgap=max(maxgap,g0,g1);assert max(g0,g1)<=eps,('ambiguous world pair gap',x,y,i,j,g0,g1)
  oc.append({'roles':[x,y],'local_geometry_exact_common_matrix':True,'old_world_count':len(p0),'new_world_count':len(p1),'normalized_candidate_count':len(pn),'same_union_count':len(pairs),'world_add':len(p1-p0),'world_lost':len(p0-p1),'robust_normalized_count':len(oldrob),'stable_actual_crossing_count':crossing0,'max_changed_ambiguous_gap_m':maxgap,'max_signed_span_difference_m':maxspan,'max_crossing_extent_difference_m':maxextent})
 out=[]
 for st,(old,ss0,cc0,w0) in zip(states,base):
  setstate(st['state']);a,ss,cc,w=snap(tr1);assert ss==ss0 and cc==cc0,('actual world carrier contact drift',st['state'],[(str(k),len(cc[k]-cc0[k]),len(cc0[k]-cc[k]))for k in cc if cc[k]!=cc0[k]])
  sr={}
  for r in (F,S):
   p0,p=old[r][0],a[r][0];assert np.array_equal(old[r][1],a[r][1])and np.array_equal(old[r][2],a[r][2]) and np.array_equal(p[hi[r]],p0[hi[r]]);disp=p-p0;err=float(np.linalg.norm(disp-D(p0),axis=1).max());assert err<c['pose_map_tol_m'];m=(np.linalg.norm(disp,axis=1)>1.e-12)[a[r][1]].any(1);qr=quality(p0,a[r][1],disp,c,R.edges(a[r][1]),m)if m.any()else {'unchanged':True};jj=np.tile(np.eye(3),(len(p0),1,1));h=c['jacobian_step_m']
   for k in range(3):
    e=np.eye(3)[k]*h;jj[:,:,k]+=(D(p0+e)-D(p0-e))/(2*h)
   sv=np.linalg.svd(jj,compute_uv=False);dt=np.linalg.det(jj);assert sv.min()>=c['jacobian_sv_min']and sv.max()<=c['jacobian_sv_max']and dt.min()>=c['jacobian_det_min'];sr[r]={'pose_map_error_m':err,'jacobian_sv_minmax':[float(sv.min()),float(sv.max())],'jacobian_det_minmax':[float(dt.min()),float(dt.max())],**qr}
  for i,q in enumerate(ei):assert np.linalg.norm(a[F][0][q]-(C[i]/1000.+scale*(old[F][0][q]-C[i]/1000.)),axis=1).max()<c['eye_similarity_tol_m']
  gap=np.linalg.norm(a[F][0][se[:,0]]-a[S][0][se[:,1]],axis=1);assert gap.max()<c['seam_gap_max_m'];oldang=angles(seam_normals(old[F][1],old[F][3],se[:,0]),seam_normals(old[S][1],old[S][3],se[:,1]));newang=angles(seam_normals(a[F][1],a[F][3],se[:,0]),seam_normals(a[S][1],a[S][3],se[:,1]));growth=newang-oldang;assert growth.max()<=c['seam_angle_growth_max_deg'] and np.percentile(growth,95)<=c['seam_p95_growth_deg'],('actual seam normal regression',growth.max(),np.percentile(growth,95))
  sp=old[S][0][old[S][1].ravel()];sn=old[S][3].reshape(-1,3);want,_=normal_transport(sp,sn,D,c['jacobian_step_m']);ne=angles(want,a[S][3].reshape(-1,3));assert np.percentile(ne,95)<=c['transport_p95_deg']and ne.max()<=c['transport_max_deg'],('physical normal transport',np.percentile(ne,95),ne.max())
  skin=0;depth=0.
  for i,(u,v)in enumerate(zip(w0,w)):
   if u is None or v is None:assert u==v;continue
   assert u[1]==v[1]and u[2]==v[2],('oral/tip first hit role/parent',i,u,v);dy=abs(u[0]-v[0]);f=u[2];moved=np.linalg.norm(a[F][0][TF[f]]-old[F][0][TF[f]],axis=1).max()>1.e-12
   if u[1]!=0 or i>=3321 or not moved:assert dy<1.e-7
   else:assert dy<=c['skin_witness_depth_max_m'];skin+=int(dy>1.e-7);depth=max(depth,dy)
  out.append({'state':st['state'],'role_quality':sr,'seam_gap_m':float(gap.max()),'seam_normal_growth_max_deg':float(growth.max()),'seam_normal_growth_p95_deg':float(np.percentile(growth,95)),'support_normal_transport_p95_max_deg':[float(np.percentile(ne,95)),float(ne.max())],'skin_witness_changed':skin,'skin_witness_depth_max_m':depth})
 setstate({})
 for r,o in obs.items():
  o.active_shape_key_index=ai[r];exact(oldpay[r],payload(o,R));assert all((K[r][n].relative_key.name,K[r][n].slider_min,K[r][n].slider_max,K[r][n].interpolation,K[r][n].vertex_group,K[r][n].mute)==meta[r][n]for n in key0[r]);assert o.data.has_custom_normals==(r==S)
 return {'decision':'PASS','static':True,'trust_scale':c['trust_scale'],'eye_scale':scale,'centers_mm':C.tolist(),'physical_epsilon_m':eps,'normalized_ocular_pairs':oc,'state_count':len(out),'states':out,'eye_plateau_counts':[len(q)for q in ei],'hard_counts':{r:len(v)for r,v in hi.items()}}

def span_extent(A,B):
 n=np.cross(A[1]-A[0],A[2]-A[0]);n/=np.linalg.norm(n);m=np.cross(B[1]-B[0],B[2]-B[0]);m/=np.linalg.norm(m);da=(A-B[0])@m;db=(B-A[0])@n;span=np.array([da.min(),da.max(),db.min(),db.max()]);d=np.cross(n,m);L=np.linalg.norm(d)
 if L<1.e-12:return span,0.
 d/=L
 def cut(t,h):
  q=[]
  for i,j in [(0,1),(1,2),(2,0)]:
   if abs(h[i])<=1.e-15:q.append(t[i])
   if h[i]*h[j]<0:q.append(t[i]+(t[j]-t[i])*(-h[i]/(h[j]-h[i])))
  if len(q)<2:return None
  w=(np.array(q)-A[0])@d;return w.min(),w.max()
 ca,cb=cut(A,da),cut(B,db)
 return span,0. if ca is None or cb is None else max(0.,min(ca[1],cb[1])-max(ca[0],cb[0]))
