"""Complementary static closed-lip purse pose with paired native oral rail
translation and a broad perioral transition; no animation/driver/neutral bake."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from perioral_reconstruction import F,edges,geom,atlas,smooth,lobe
from infraorbital_pad import capsule_aabb

def station_chart(P,T,M,c):
    E=edges(T);ch=atlas(P,T,M,E,c)
    u=np.array(ch['seam','upper'][3]);l=np.array(ch['seam','lower'][3]);assert len(u)==len(l) and u[0]==l[0] and u[-1]==l[-1]
    assert np.all(np.diff(P[u,0])>0) and np.all(np.diff(P[l,0])>0)
    pair=np.column_stack((u,l));center=(P[u]+P[l])/2
    station=np.linspace(0.,1.,len(u));mx=PchipInterpolator(station,center[:,0]);upx=PchipInterpolator(P[u,0],station);lox=PchipInterpolator(P[l,0],station)
    # Shared physical strip: paired banks have exactly the same displacement
    # at each ordered station. The actual interior uses harmonic station
    # propagation through the original closure triangulation.
    ids=np.unique(T[M==2]);b={int(i):v for i,v in zip(u,station)};b.update({int(i):v for i,v in zip(l,station)})
    st=np.zeros(len(P));fixed=np.array(sorted(b),int);st[fixed]=[b[i] for i in fixed];free=np.setdiff1d(ids,fixed)
    g=edges(T[M==2]);e=np.asarray(sorted(g));lens=np.linalg.norm(P[e[:,1]]-P[e[:,0]],axis=1);ii=np.r_[e[:,0],e[:,1]];jj=np.r_[e[:,1],e[:,0]]
    W=coo_matrix((np.r_[1/lens,1/lens],(ii,jj)),shape=(len(P),len(P))).tocsr();L=diags(np.asarray(W.sum(1)).ravel())-W
    if len(free):st[free]=spsolve(L[free][:,free],-L[free][:,fixed]@st[fixed])
    assert st[ids].min()>=-1e-10 and st[ids].max()<=1.+1e-10
    return ch,pair,ids,st,mx,upx,lox

def quality(P,T,D,ep,core,c):
    Q=P[T];V=(P+D)[T];A,N=geom(P,T);B,X=geom(P+D,T)
    U=np.stack((Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]),axis=2);W=np.stack((V[:,1]-V[:,0],V[:,2]-V[:,0]),axis=2)
    G=U.transpose(0,2,1)@U;H=W.transpose(0,2,1)@W;K=np.linalg.inv(np.linalg.cholesky(G));sv=np.sqrt(np.maximum(0,np.linalg.eigvalsh(K@H@K.transpose(0,2,1))))
    a=np.degrees(np.arccos(np.clip((N[ep[:,0]]*N[ep[:,1]]).sum(1),-1,1)));b=np.degrees(np.arccos(np.clip((X[ep[:,0]]*X[ep[:,1]]).sum(1),-1,1)));dot=(N*X).sum(1);out={}
    def stats(i):
        return {'area_min':float((B/A)[i].min()),'area_max':float((B/A)[i].max()),'stretch_min':float(sv[i].min()),'stretch_max':float(sv[i].max()),'normal_dot_min':float(dot[i].min())}
    out['core']=stats(core);out['collar']=stats(~core);out['hinge_growth_collar_deg']=float((b-a)[~core[ep].all(1)].max());out['hinge_growth_core_deg']=float((b-a)[core[ep].all(1)].max());out['new_over90']=int(sum((b>90)&(a<=90)))
    def passes(d,g):return d['area_min']>=g['area_min'] and d['area_max']<=g['area_max'] and d['stretch_min']>=g['stretch_min'] and d['stretch_max']<=g['stretch_max'] and d['normal_dot_min']>=g['normal_dot_min']
    out['pass']=bool(passes(out['core'],c['core_gate']) and passes(out['collar'],c['collar_gate']) and out['hinge_growth_collar_deg']<=c['collar_gate']['max_growth_deg'] and out['new_over90']==0)
    return out

def combined_aabb_clear(Ps,T,parents,D,Lo,Hi):
    G=np.asarray([p[T[parents]] for p in Ps]);H=G+D[T[parents]][None]
    ql=np.minimum(G,H).min((0,2));qh=np.maximum(G,H).max((0,2))
    biglo=ql.min(0);bighi=qh.max(0);ids=np.flatnonzero(np.all((Lo<=bighi)&(Hi>=biglo),axis=1));blocked=set()
    for i in range(0,len(ids),256):
        J=ids[i:i+256]
        block=np.any(np.all((Lo[J,None,:]<=qh[None])&(Hi[J,None,:]>=ql[None]),axis=2),axis=0)
        blocked.update(parents[block].tolist())
    return sorted(blocked),len(ids)

def make(a,statecfg,c):
    P=a[F+'__P']*1000.;T=a[F+'__T'];M=a[F+'__M'];n=len(P);E=edges(T);ep=np.array([E[e] for e in sorted(E) if len(E[e])==2]);ch,pair,rail,station,mx,upx,lox=station_chart(P,T,M,c)
    lip=np.unique(T[M!=0]);lo=P[lip].min(0);hi=P[lip].max(0);cx=(lo[0]+hi[0])*.5;rx=(hi[0]-lo[0])*.5
    x,y,z=P.T;wx=1.-smooth((abs(x-cx)-rx)/c['side_margin_mm']);wz=smooth((z-(lo[2]-c['lower_margin_mm']))/c['lower_margin_mm'])*(1.-smooth((z-hi[2])/c['upper_margin_mm']));wy=1.-smooth((y-hi[1])/c['posterior_margin_mm']);w=wx*wz*wy
    # Shared seam station interpolation in both upper/lower material banks.
    s0=pair[:,0];s1=pair[:,1];xp=np.clip(x,P[s0,0].min()+.001,P[s0,0].max()-.001);xm=np.clip(x,P[s1,0].min()+.001,P[s1,0].max()-.001)
    su=upx(xp);sl=lox(xm);zu=ch['seam','upper'][0](xp);zl=ch['seam','lower'][0](xm)
    middle=(zu+zl)*.5;above=z>middle
    st=np.where(above,su,sl);xrail=mx(st)
    dz=np.where(above,z-zu,zl-z);upside=ch['outer','upper'][0](np.clip(x,ch['outer','upper'][1]+.01,ch['outer','upper'][2]-.01));loside=ch['outer','lower'][0](np.clip(x,ch['outer','lower'][1]+.01,ch['outer','lower'][2]-.01));thickness=np.maximum(np.where(above,upside-zu,zl-loside),c['corner_chart_minimum_mm']);corner_chart=smooth(np.minimum(st,1-st)/c['corner_chart_fade'])
    u=dz/thickness
    # Smoothly transition from common transported sealed rail to broader
    # perioral muscle compression. The crease strip is overridden by its
    # same-station law so paired local offsets are invariant exactly.
    blend=smooth(np.maximum(dz,0.)/c['rail_blend_mm']);xr=(1-blend)*xrail+blend*x
    central=np.exp(-((xr-cx)/(rx*c['central_fraction']))**2);D=np.zeros_like(P)
    D[:,0]=-c['gather_fraction']*(xr-cx)*w
    D[:,1]=-c['forward_mm']*w*(c['corner_forward_ratio']+(1-c['corner_forward_ratio'])*central)
    D[:,1]-=c['body_roll_mm']*w*central*corner_chart*lobe(u,*c['body_chart'])
    D[:,2]=np.where(above,c['upper_eversion_mm'],-c['lower_eversion_mm'])*w*central*corner_chart*smooth(np.maximum(u,0)/c['eversion_rise_chart'])
    # Rail and both seam banks translate together; preserve all original
    # pair vectors, including a tiny pre-existing nonzero separation.
    X=mx(station[rail]);g=np.exp(-((X-cx)/(rx*c['central_fraction']))**2)
    D[rail,0]=-c['gather_fraction']*(X-cx);D[rail,1]=-c['forward_mm']*(c['corner_forward_ratio']+(1.-c['corner_forward_ratio'])*g);D[rail,2]=0.
    assert np.array_equal(D[pair[:,0]],D[pair[:,1]])
    lock=set(T[a[F+'__external_contact_parents']].ravel())
    for k in a.files:
        if k.startswith(F+'__group__E24 '):lock.update(np.flatnonzero(a[k]>0))
        if k.endswith('__attr__d33_attach_triangle'):lock.update(T[np.asarray(a[k],int)].ravel())
    for e in E:
        if len(E[e])==1:lock.update(e)
    lock.update(np.flatnonzero((z>=c['nasal_protect_z_mm'])|(z<=c['lowermost_protect_z_mm'])))
    L=np.array(sorted(lock),int);assert max(np.linalg.norm(D[L],axis=1))<1e-10,('protected rows would move',np.flatnonzero(np.any(D[L]!=0,axis=1)).size);D[L]=0
    cv=(abs(x-cx)<=rx+c['core_side_margin_mm'])&(z>=lo[2]-c['core_z_margin_mm'])&(z<=hi[2]+c['core_z_margin_mm'])&(y<=c['core_y_limit_mm'])
    core=(M!=0)|cv[T].all(1);used=np.flatnonzero(np.any(D[T]!=0,axis=(1,2)))
    stlist=statecfg['states'];names=statecfg['key_values'];pk=next(k for k in names if 'Gentle purse' in k);ck=next(k for k in names if 'cranial volume' in k)
    ids=[i for i,st in enumerate(stlist) if st.get(pk,names[pk])==0. and st.get(ck,names[ck])==1.];Ps=[a[F+'__state_'+str(i)+'__P']*1000 for i in ids];assert any(np.array_equal(P,p) for p in Ps)
    loA,hiA=capsule_aabb(a);rows=[]
    for scale in c['trust_scales']:
        Q=D*scale;vs=[quality(p,T,Q*d,ep,core,c) for p in Ps for d in c['test_values']];p1=P+Q
        row={'scale':scale,'pass_quality':all(q['pass'] for q in vs),'core':{k:(max(q['core'][k] for q in vs) if k.endswith('_max') else min(q['core'][k] for q in vs))for k in vs[0]['core']},'collar':{k:(max(q['collar'][k] for q in vs) if k.endswith('_max') else min(q['collar'][k] for q in vs))for k in vs[0]['collar']},'max_growth_collar_deg':max(q['hinge_growth_collar_deg'] for q in vs),'max_growth_core_deg':max(q['hinge_growth_core_deg'] for q in vs),'new_over90':max(q['new_over90'] for q in vs),'lip_width_mm':float(np.ptp(p1[lip,0])),'lip_width_ratio':float(np.ptp(p1[lip,0])/np.ptp(P[lip,0])),'lip_height_mm':float(np.ptp(p1[lip,2])),'center_rail_forward_mm':float(-Q[pair[len(pair)//2],1].mean()),'max_delta_mm':float(np.linalg.norm(Q,axis=1).max())}
        block,seg=combined_aabb_clear(Ps,T,used,Q,loA,hiA);row['capsule_aabb_blocked_parents']=len(block);row['capsule_segments_candidate']=seg;row['pass_intent']=bool(row['lip_width_ratio']<=c['maximum_width_ratio'] and row['center_rail_forward_mm']>=c['minimum_rail_forward_mm'] and row['lip_height_mm']>=c['minimum_height_mm']);rows.append(row)
        if row['pass_quality'] and row['pass_intent'] and not block:D=Q;break
    else:return None,L,core,pair,{'decision':'HOLD','scales':rows,'affected_parents':used.tolist(),'core_parents':np.flatnonzero(core).tolist(),'pose_state_ids':ids}
    return D/1000.,L,core,pair,{'decision':'MODEL_PASS','scales':rows,'moved_vertices':int(np.any(D!=0,axis=1).sum()),'affected_parents':used.tolist(),'core_parents':np.flatnonzero(core).tolist(),'pair_stations':pair.tolist(),'pose_state_ids':ids,'quality_sweep':len(Ps)*len(c['test_values']),'all_rail_pair_delta_exact':True,'scope':'Static expression alternative; D36=0 and crown=1, old state replay at new key0; actual native rays/contact required.'}

def main():
    p=argparse.ArgumentParser()
    for k in ('native','states','config','field','report'):p.add_argument('--'+k,required=True)
    a=p.parse_args();D,L,core,pair,r=make(np.load(a.native),json.load(open(a.states)),json.load(open(a.config)));Path(a.report).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ('affected_parents','core_parents','pair_stations')},indent=2),flush=True)
    if D is not None:np.savez_compressed(a.field,delta=D,locked=L,core=core,pairs=pair,affected_parents=np.asarray(r['affected_parents']),pose_state_ids=np.asarray(r['pose_state_ids']))
if __name__=='__main__':main()
