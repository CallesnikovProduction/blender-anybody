import numpy as np,json,collections,itertools,argparse
from pathlib import Path
from scipy.optimize import least_squares
def smooth(x):
 r=np.clip(x,0.,1.);return r*r*r*(10+r*(-15+6*r))
def win(x,a,b,l,h):return smooth((x-a)/l)*smooth((b-x)/h)
def eye_weights(P,c):
 out=[]
 for lo,hi,fl,fh in c['eye_boxes_mm']:
  lo=np.asarray(lo);hi=np.asarray(hi);fl=np.asarray(fl);fh=np.asarray(fh);out.append(np.prod(smooth((P-lo+fl)/fl)*smooth((hi+fh-P)/fh),axis=1))
 w=np.asarray(out);assert (w[0]*w[1]).max()<1.e-12;return w
def raw_basis(P,c,centers):
 x=P[:,0]-c['xcenter_mm'];y=P[:,1];z=P[:,2];a=abs(x);w=eye_weights(P,c);r0,rw=c['radial'];g=smooth((a-r0)/rw)*win(y,*c['envelope_y'])*win(z,*c['envelope_z']);y0,yw,z0,zw=c['posterior'];g*=1-smooth((y-y0)/yw)*(1-smooth((z0-z)/zw));xl,xw,yl,yw,zl,zw=c['old_join_protect'];g*=1-smooth((a-xl)/xw)*smooth((y-yl)/yw)*smooth((z-zl)/zw);g*=1-np.sum(w,axis=0);G=np.c_[a,y,z];B=[]
 for m in c['modes']:
  v=np.tile(m['direction'],(len(P),1)).astype(float);v[:,0]*=np.sign(x);q=np.exp(-.5*np.sum(((G-np.asarray(m['center_mm']))/np.asarray(m['sigma_mm']))**2,axis=1))*g;B.append(v*q[:,None])
 B.append(c['max_eye_scale_fraction']*sum((P-q)*v[:,None]for q,v in zip(centers,w)));B=np.asarray(B).transpose(1,2,0);B[abs(B)<1.e-12]=0.;return B
def field(P_m,c,centers_mm,norm,coeff):return np.einsum('ijk,k->ij',raw_basis(np.asarray(P_m)*1000.,c,centers_mm)/np.asarray(norm)[None,None,:],np.asarray(coeff))/1000.
def edges(T):
 E=collections.defaultdict(list)
 for i,t in enumerate(T):
  for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append(i)
 return E
def read_cases(c):
 out=[];J=json.loads(Path(c['N2_family']).read_text())
 for frame,fr in J['frames'].items():
  for ca in J['families'][frame]:
   if ca['admissible']:out.append({'group':'N2','frame':frame,'cam':ca,'width':fr['size'][0],'rows':[(i,r['xy'],r['side'],r['normal_visible'][0],r['sigma_px'],i<fr['n_exterior'])for i,r in enumerate(fr['trace'])],'chords':None})
 J=json.loads(Path(c['V06_family']).read_text())
 for frame,fr in J['frames'].items():
  for fam in J['families']:
   if fam['acceptable_all']:out.append({'group':'V06','frame':frame,'cam':fam['views'][frame],'width':J['image_size'][0],'rows':[(i,r['xy'],r['side'],r['normal_visible'][0],r['sigma_px'],fr['group'] in c['V06_fit_groups'] and r['xy'][1]>=c['V06_lower_row_min'])for i,r in enumerate(fr['trace'])],'chords':None})
 J=json.loads(Path(c['eye_family']).read_text())
 for frame,cams in J.items():
  group='N2eye' if frame.startswith('N2')else 'V06eye';sig=c['eye_sigmas'][frame]
  for ca in cams:out.append({'group':group,'frame':frame,'cam':ca,'width':c['eye_image_widths'][group],'rows':[],'chords':(ca['observed_width'],sig)})
 return out
def solve(PF,PS,T,U,centers,c):
 V=PF*1000.;W=PS*1000.;P=np.vstack([V,W]);TT=np.vstack([T,U+len(V)]);n=len(P);base=raw_basis(P,c,centers);norm=np.linalg.norm(base,axis=1).max(0);assert np.all(norm>0);B=base/norm[None,None,:];mx=np.asarray([m['max_mm']for m in c['modes']]+[norm[-1]]);can=np.asarray(c['canthi_pairs'],int);FE=np.asarray(list(edges(T)),int);cases=read_cases(c);missing=[]
 for ca in cases:
  K=ca['cam'];ca['R']=np.asarray(K['R']);ca['t']=np.asarray(K['t']);ca['f']=K['f'];ca['c']=np.asarray(K['c']);ca['mirror']=K['mirror'];idx=can.ravel() if ca['chords'] else np.arange(len(V));ca['A0']=V[idx]@ca['R'].T/1000+ca['t'];ca['dA']=np.einsum('vjk,ij->vik',B[idx],ca['R'])/1000;a=ca['A0'];u=a[:,:2]/a[:,2,None]*ca['f']+ca['c'];u[:,0]=ca['width']-1-u[:,0] if ca['mirror'] else u[:,0]
  if ca['chords']:ca['order']=np.argsort(u.reshape(2,2,2).mean(1)[:,0]);continue
  rows=[];yy=u[FE,1]
  for r in ca['rows']:
   ok=((yy[:,0]-r[1][1])*(yy[:,1]-r[1][1])<=0)&(abs(yy[:,1]-yy[:,0])>1.e-8)
   if ok.any():rows.append(r)
   else:missing.append((ca['group'],ca['frame'],r[0]))
  ca['rows']=rows
 def evaluate(coeff):
  rr=[];jj=[];tags=[];lost=[]
  for ca in cases:
   A=ca['A0']+np.einsum('vik,k->vi',ca['dA'],coeff);f=ca['f'];u=A[:,:2]/A[:,2,None]*f+ca['c'];j=f*(ca['dA'][:,:2,:]*A[:,2,None,None]-A[:,:2,None]*ca['dA'][:,2,None,:])/(A[:,2,None,None]**2)
   if ca['mirror']:u[:,0]=ca['width']-1-u[:,0];j[:,0]*=-1
   for ix,xy,side,ns,sig,active in ca['rows']:
    v=u[FE,1];d=v[:,1]-v[:,0];ok=((v[:,0]-xy[1])*(v[:,1]-xy[1])<=0)&(abs(d)>1.e-8);tt=np.divide(xy[1]-v[:,0],d,out=np.zeros_like(d),where=ok);xx=u[FE[:,0],0]+tt*(u[FE[:,1],0]-u[FE[:,0],0]);ids=np.flatnonzero(ok)
    if len(ids)==0:
     rr.append(20.);jj.append(np.zeros(len(mx)));lost.append((ca['group'],ca['frame'],ix))
    else:
     i=ids[np.argmin(xx[ids])if side=='left'else np.argmax(xx[ids])];a,b=FE[i];q=tt[i];der=(1-q)*j[a,0]+q*j[b,0]-(u[b,0]-u[a,0])/d[i]*((1-q)*j[a,1]+q*j[b,1]);rr.append((xx[i]-xy[0])*ns/sig);jj.append(der*ns/sig)
    tags.append((ca['group'],ca['frame'],ix,active))
   if ca['chords']:
    obs,sig=ca['chords']
    for i,side in enumerate(ca['order']):
     a,b=2*side,2*side+1;d=u[a]-u[b];L=np.linalg.norm(d);rr.append((L-obs[i])/sig[i]);jj.append((d/L)@(j[a]-j[b])/sig[i]);tags.append((ca['group'],ca['frame'],i,i==0))
  return np.asarray(rr),np.asarray(jj),tags,lost
 zero=np.zeros(len(mx));r0,J0,tags,lost=evaluate(zero);assert not lost;grp=collections.defaultdict(list)
 for i,t in enumerate(tags):grp[t[:3]].append(i)
 active=np.zeros(len(r0),bool);obs=[]
 for tag,ids in grp.items():
  ids=np.asarray(ids);r=r0[ids];rob=max(np.mean(r>1),np.mean(r<-1));opp=min(np.mean(r>1),np.mean(r<-1));ok=tags[ids[0]][3] and rob>=c['sign_consensus'] and opp<=c['opposite_limit'];active[ids]=ok;obs.append({'id':tag,'baseline_median_sigma':float(np.median(r)),'sign_consensus':float(rob),'opposite':float(opp),'active':bool(ok)})
 w=np.zeros(len(r0))
 for g,ww in c['group_weights'].items():
  m=np.asarray([t[0]==g for t in tags]);w[m&active]=np.sqrt(ww/max(1,np.count_nonzero(m&active)));w[m&~active]=np.sqrt(ww*c['guard_weight']/max(1,np.count_nonzero(m&~active)))
 sv=np.linalg.svd(J0[active]*w[active,None],compute_uv=False)
 def tri(P):
  a=P[TT];nn=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);rr=np.linalg.norm(nn,axis=1);return rr,nn/rr[:,None]
 pr=np.asarray([v for v in edges(TT).values()if len(v)==2]);a0,n0=tri(P);ch0=np.linalg.norm(n0[pr[:,0]]-n0[pr[:,1]],axis=1);ang0=np.degrees(2*np.arcsin(np.clip(ch0/2,0,1)));allow=2*np.sin(np.deg2rad(np.minimum(ang0+c['soft_growth_deg'],179.5))/2);BT=B[TT].transpose(0,1,3,2);UU=BT[:,1]-BT[:,0];VV=BT[:,2]-BT[:,0]
 mass=np.zeros(n)
 for i in range(3):np.add.at(mass,TT[:,i],a0/6)
 mass/=mass.sum();reg=np.vstack([B.reshape(-1,len(mx))*np.sqrt(np.repeat(mass,3))[:,None]*c['mass_reg'],np.eye(len(mx))*c['coefficient_reg']]);last=None;res=None;Jac=None
 def prep(co):
  nonlocal last,res,Jac
  if last is not None and np.array_equal(co,last):return
  r,J,_,_=evaluate(co);q=np.zeros_like(r);dq=np.zeros_like(r);q[active]=np.sign(r[active])*np.maximum(abs(r[active])-1.,0.);dq[active]=(abs(r[active])>1.);lim=abs(r0)+c['guard_sigma_slack'];q[~active]=np.maximum(abs(r[~active])-lim[~active],0.);dq[~active]=np.sign(r[~active])*(q[~active]>0);v=abs(q);fac=np.ones_like(q);h=c['huber_sigma'];m=v>h;fac[m]=h/np.sqrt(2*h*v[m]-h*h);q[m]=np.sign(q[m])*np.sqrt(2*h*v[m]-h*h);rQ=w*q;JQ=J*(w*dq*fac)[:,None]
  D=np.einsum('ijk,k->ij',B,co);A,N=tri(P+D);edged=N[pr[:,0]]-N[pr[:,1]];ch=np.linalg.norm(edged,axis=1);qE=np.maximum(ch-allow,0);m=qE>0;JE=np.zeros((len(pr),len(co)))
  if m.any():
   L=pr[m];ids=np.unique(L);Q=(P+D)[TT[ids]];u=Q[:,1]-Q[:,0];v=Q[:,2]-Q[:,0];dn=(np.cross(UU[ids],v[:,None,:])+np.cross(u[:,None,:],VV[ids]))/A[ids,None,None];dn-=np.einsum('fkj,fj->fk',dn,N[ids])[:,:,None]*N[ids,None,:];dd=dn[np.searchsorted(ids,L[:,0])]-dn[np.searchsorted(ids,L[:,1])];JE[m]=np.einsum('fkj,fj->fk',dd,edged[m]/ch[m,None])
  res=np.r_[rQ,reg@co,c['normal_penalty']*qE];Jac=np.vstack([JQ,reg,c['normal_penalty']*JE]);last=co.copy()
 lo=-mx.copy();lo[-1]=0.;start=.10*mx;sol=least_squares(lambda co:(prep(co),res)[1],start,jac=lambda co:(prep(co),Jac)[1],bounds=(lo,mx),x_scale='jac',max_nfev=c['max_nfev'],ftol=1.e-6,gtol=1.e-6,xtol=1.e-6)
 co=sol.x;D=np.einsum('ijk,k->ij',B,co);A,N=tri(P+D);ang=np.degrees(2*np.arcsin(np.clip(np.linalg.norm(N[pr[:,0]]-N[pr[:,1]],axis=1)/2,0,1)));r1,_,_,lost=evaluate(co)
 report={'coeff_mm':co.tolist(),'basis_peak':norm.tolist(),'eye_scale':float(1+c['max_eye_scale_fraction']*co[-1]/norm[-1]),'solver_success':bool(sol.success),'nfev':sol.nfev,'source_singular_values':sv.tolist(),'baseline_unavailable_rows':missing,'candidate_lost_rows':lost,'obs':obs,'max_delta_mm':float(np.linalg.norm(D,axis=1).max()),'max_xyz_mm':abs(D).max(0).tolist(),'area_minmax':[float(min(A/a0)),float(max(A/a0))],'normal_dot_min':float(np.sum(N*n0,axis=1).min()),'max_true_dihedral_growth_deg':float(max(ang-ang0)),'moved_gt_0p05mm':int(np.count_nonzero(np.linalg.norm(D,axis=1)>.05)),'scores':[]}
 for tag,ids in grp.items():
  ids=np.asarray(ids);g=abs(r0[ids])-abs(r1[ids]);report['scores'].append({'id':tag,'base_med_sigma':float(np.median(abs(r0[ids]))),'new_med_sigma':float(np.median(abs(r1[ids]))),'gain_med_sigma':float(np.median(g)),'adverse_p90_sigma':float(np.percentile(-g,90)),'worst_regression_sigma':float(-min(g))})
 return D[:len(V)]/1000.,D[len(V):]/1000.,report
def main():
 p=argparse.ArgumentParser();p.add_argument('--native',required=True);p.add_argument('--config',required=True);p.add_argument('--out',required=True);p.add_argument('--report',required=True);a=p.parse_args();c=json.load(open(a.config));z=np.load(a.native);F,S=c['carrier_roles'];centers=np.asarray([(z[k+'__P'].min(0)+z[k+'__P'].max(0))*.5*1000 for k in c['sclera_roles']]);DF,DS,r=solve(z[F+'__P'],z[S+'__P'],z[F+'__T'],z[S+'__T'],centers,c);np.savez_compressed(a.out,face_delta=DF,support_delta=DS,centers_mm=centers,basis_peak=r['basis_peak'],coeff_mm=r['coeff_mm']);Path(a.report).write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items()if k not in ('obs','scores','baseline_unavailable_rows')})
if __name__=='__main__':main()
