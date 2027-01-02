"""Single causal repair for a closed-lip static pose.

Instead of moving the full-height rectangular upper perioral block, use the
actual upper border chart to distribute a broad meridional displacement and
concentrate forward movement near the shared sealed rail. The same prospective
core/collar constraints and meaningful pose targets remain in force.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from perioral_reconstruction import F,edges,smooth,lobe
from static_purse import station_chart,quality,combined_aabb_clear
from infraorbital_pad import capsule_aabb

def solve(a,stcfg,c,opt):
    P=a[F+'__P']*1000.;T=a[F+'__T'];M=a[F+'__M'];n=len(P);E=edges(T);ep=np.array([E[e]for e in sorted(E)if len(E[e])==2]);ch,pair,rail,st,mx,upx,lox=station_chart(P,T,M,c)
    lip=np.unique(T[M!=0]);lo=P[lip].min(0);hi=P[lip].max(0);cx=(lo[0]+hi[0])/2;rx=(hi[0]-lo[0])/2
    x,y,z=P.T;xx=x-cx;wx=1-smooth((abs(xx)-rx)/opt['side_margin_mm']);wy=1-smooth((y-hi[1])/opt['posterior_margin_mm'])
    # Per-x actual upper lip border; extend smooth skin transition
    # down at the lateral corner. No displacement near nasal protected
    # z plane, with analytic zero derivative as the support ends.
    U=ch['outer','upper'];L=ch['outer','lower'];top=U[0](np.clip(x,U[1]+.001,U[2]-.001));bot=L[0](np.clip(x,L[1]+.001,L[2]-.001))
    topend=np.minimum(top+opt['upper_margin_mm'],c['nasal_protect_z_mm']);lowend=np.maximum(bot-opt['lower_margin_mm'],c['lowermost_protect_z_mm'])
    wz=(1-smooth((z-top)/np.maximum(topend-top,.01)))*smooth((z-lowend)/np.maximum(bot-lowend,.01));w=wx*wy*wz
    pu,pl=pair[:,0],pair[:,1];xp=np.clip(x,P[pu,0].min()+.001,P[pu,0].max()-.001);xm=np.clip(x,P[pl,0].min()+.001,P[pl,0].max()-.001)
    s0=upx(xp);s1=lox(xm);zu=ch['seam','upper'][0](xp);zl=ch['seam','lower'][0](xm);above=z>(zu+zl)*.5
    sta=np.where(above,s0,s1);xr=mx(sta);dz=np.where(above,z-zu,zl-z);th=np.maximum(np.where(above,top-zu,zl-bot),c['corner_chart_minimum_mm'])
    t=dz/th;blend=smooth(np.maximum(dz,0)/opt['rail_blend_mm']);xr=xr*(1-blend)+x*blend;central=np.exp(-((xr-cx)/(rx*c['central_fraction']))**2);endgate=smooth(np.minimum(sta,1-sta)/c['corner_chart_fade'])
    # Separate physically coherent modes. Rail translation and upper/lower
    # bank translations use the same mapped station. Upper skin and upper
    # border travel substantially less than the closed lip center, fixing
    # the causal hinge across coarse nasal-lip transition triangles.
    modes=[]
    z0=np.zeros_like(P);xxmode=z0.copy();xxmode[:,0]=-(xr-cx)*w*(1-np.where(above,opt['upper_x_taper'],opt['lower_x_taper'])*smooth(np.maximum(t,0.)))
    XX=mx(st[rail]);rad=np.exp(-((XX-cx)/(rx*c['central_fraction']))**2);xxmode[rail,0]=-(XX-cx);modes.append(xxmode)
    yy=z0.copy();ytap=1-np.where(above,opt['upper_y_taper'],opt['lower_y_taper'])*smooth(np.maximum(t,0.)/opt['border_taper_chart'])
    yy[:,1]=-w*(c['corner_forward_ratio']+(1-c['corner_forward_ratio'])*central)*ytap;yy[rail,1]=-(c['corner_forward_ratio']+(1-c['corner_forward_ratio'])*rad);modes.append(yy)
    for isupper in (True,False):
        q=z0.copy();q[:,1]=-w*central*endgate*lobe(t,*opt['body_chart'])*(above==isupper);q[rail]=0;modes.append(q)
    for isupper in (True,False):
        q=z0.copy();q[:,2]=(1 if isupper else -1)*w*central*endgate*smooth(np.maximum(t,0)/opt['eversion_rise_chart'])*(above==isupper);q[rail]=0;modes.append(q)
    B=np.asarray(modes).transpose(1,2,0);assert np.array_equal(B[pair[:,0]],B[pair[:,1]])
    lock=set(T[a[F+'__external_contact_parents']].ravel())
    for k in a.files:
        if k.startswith(F+'__group__E24 '):lock.update(np.flatnonzero(a[k]>0))
        if k.endswith('__attr__d33_attach_triangle'):lock.update(T[np.asarray(a[k],int)].ravel())
    for e in E:
        if len(E[e])==1:lock.update(e)
    lock.update(np.flatnonzero((z>=c['nasal_protect_z_mm'])|(z<=c['lowermost_protect_z_mm'])))
    L=np.array(sorted(lock),int);assert np.max(abs(B[L]))<1e-10;B[L]=0
    cv=(abs(x-cx)<=rx+c['core_side_margin_mm'])&(z>=lo[2]-c['core_z_margin_mm'])&(z<=hi[2]+c['core_z_margin_mm'])&(y<=c['core_y_limit_mm']);core=(M!=0)|cv[T].all(1)
    used=np.flatnonzero(np.any(B[T]!=0,axis=(1,2,3)));eids=np.flatnonzero(np.isin(ep,used).any(1));subtri=np.unique(np.r_[used,ep[eids].ravel()]);emap=np.full(len(T),-1,int);emap[subtri]=np.arange(len(subtri));ee=emap[ep[eids]];co=core[subtri];collar_e=~core[ep[eids]].all(1)
    keys=stcfg['key_values'];pk=next(k for k in keys if 'Gentle purse' in k);ck=next(k for k in keys if 'cranial volume' in k);ids=[i for i,s in enumerate(stcfg['states'])if s.get(pk,keys[pk])==0 and s.get(ck,keys[ck])==1]
    Ps=[a[F+'__state_'+str(i)+'__P']*1000 for i in ids]
    unique=list({p[np.unique(T[subtri])].tobytes():p for p in Ps}.values());V=np.array([p[T[subtri]]for p in unique]);U=np.stack((V[:,:,1]-V[:,:,0],V[:,:,2]-V[:,:,0]),axis=-1);C0=np.cross(U[:,:,:,0],U[:,:,:,1]);A0=np.linalg.norm(C0,axis=2);N=C0/A0[:,:,None];K=np.linalg.inv(np.linalg.cholesky(U.transpose(0,1,3,2)@U));theta0=np.degrees(np.arccos(np.clip((N[:,ee[:,0]]*N[:,ee[:,1]]).sum(2),-1,1)))
    def measure(q):
        D=B@q;d=D[T[subtri]];W=U+np.stack((d[:,1]-d[:,0],d[:,2]-d[:,0]),axis=-1)[None];C1=np.cross(W[:,:,:,0],W[:,:,:,1]);A=np.linalg.norm(C1,axis=2);X=C1/A[:,:,None];dot=(X*N).sum(2);H=W.transpose(0,1,3,2)@W;G=K@H@K.transpose(0,1,3,2);tr=G[:,:,0,0]+G[:,:,1,1];disc=np.sqrt(np.maximum((G[:,:,0,0]-G[:,:,1,1])**2+4*G[:,:,0,1]**2,0.));slo=np.sqrt(np.maximum((tr-disc)/2,0));shi=np.sqrt(np.maximum((tr+disc)/2,0));theta=np.degrees(np.arccos(np.clip((X[:,ee[:,0]]*X[:,ee[:,1]]).sum(2),-1,1)))
        vals=[]
        for i in (co,~co):
            vals.append(np.column_stack((np.min((A/A0)[:,i],axis=1),np.max((A/A0)[:,i],axis=1),np.min(slo[:,i],axis=1),np.max(shi[:,i],axis=1),np.min(dot[:,i],axis=1))))
        vals.extend((np.max((theta-theta0)[:,collar_e],axis=1)[:,None],np.max(np.where(theta0<=90,theta,-180),axis=1)[:,None]))
        return np.concatenate(vals,axis=1)
    # Internally tighter margins than frozen native acceptance.
    limits=np.array(opt['interior_limits']);sig=np.array([1,-1,1,-1,1,1,-1,1,-1,1,-1,-1])
    def constraints(q):return ((measure(q)-limits[None])*sig[None]).ravel()
    def intent(q):
        D=B@q;Q=P+D;return np.array([(c['maximum_width_ratio']*np.ptp(P[lip,0])-np.ptp(Q[lip,0])),(-D[pair[len(pair)//2],1].mean()-c['minimum_rail_forward_mm']),(np.ptp(Q[lip,2])-c['minimum_height_mm'])])
    target=np.asarray(opt['target_coefficients']);sc=np.asarray(opt['coefficient_scale']);fn=lambda q:float(np.sum(((q-target)/sc)**2));jac=lambda q:2*(q-target)/sc**2
    rows=[]
    def cb(q):
        r=[float(fn(q)),float(constraints(q).min()),*intent(q).tolist()];rows.append(r)
        if len(rows)%5==0:print('P1 conditioning',len(rows),r,flush=True)
    x0=np.asarray(opt['initial_coefficients']);print('P1 setup',len(used),len(subtri),len(unique),constraints(x0).min(),intent(x0).tolist(),flush=True)
    res=minimize(fn,x0,jac=jac,bounds=opt['bounds'],constraints=[{'type':'ineq','fun':constraints},{'type':'ineq','fun':intent}],method='SLSQP',callback=cb,options={'maxiter':opt['maxiter'],'ftol':opt['ftol'],'eps':opt['diff_step']})
    D=B@res.x;vs=[quality(p,T,D*v,ep,core,c)for p in Ps for v in c['test_values']];used=np.flatnonzero(np.any(D[T]!=0,axis=(1,2)));loA,hiA=capsule_aabb(a);block,seg=combined_aabb_clear(Ps,T,used,D,loA,hiA);Q=P+D
    rr={'decision':'MODEL_PASS' if all(q['pass']for q in vs) and np.min(intent(res.x))>=-1e-8 and not block else'HOLD','optimizer_success':bool(res.success),'optimizer_message':str(res.message),'iterations':int(res.nit),'coefficients':res.x.tolist(),'quality_state_count':len(vs),'intent_slack':intent(res.x).tolist(),'interior_quality_margin':float(constraints(res.x).min()),'core':{k:(max(q['core'][k]for q in vs)if k.endswith('_max')else min(q['core'][k]for q in vs))for k in vs[0]['core']},'collar':{k:(max(q['collar'][k]for q in vs)if k.endswith('_max')else min(q['collar'][k]for q in vs))for k in vs[0]['collar']},'max_growth_collar_deg':max(q['hinge_growth_collar_deg']for q in vs),'max_growth_core_deg':max(q['hinge_growth_core_deg']for q in vs),'new_over90':max(q['new_over90']for q in vs),'lip_width_mm':float(np.ptp(Q[lip,0])),'lip_width_ratio':float(np.ptp(Q[lip,0])/np.ptp(P[lip,0])),'lip_height_mm':float(np.ptp(Q[lip,2])),'center_rail_forward_mm':float(-D[pair[len(pair)//2],1].mean()),'max_move_mm':float(np.linalg.norm(D,axis=1).max()),'pair_delta_max_m':float(np.linalg.norm(D[pair[:,0]]-D[pair[:,1]],axis=1).max()/1000),'affected_parents':used.tolist(),'blocked_capsule_parents':block,'capsule_candidate_segments':seg,'core_parents':np.flatnonzero(core).tolist(),'pose_state_ids':ids,'history':rows}
    return D/1000.,L,core,pair,rr
def main():
    p=argparse.ArgumentParser()
    for k in ('native','states','config','conditioning','field','report'):p.add_argument('--'+k,required=True)
    a=p.parse_args();D,L,core,pair,r=solve(np.load(a.native),json.load(open(a.states)),json.load(open(a.config)),json.load(open(a.conditioning)));Path(a.report).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ('history','affected_parents','core_parents')},indent=2),flush=True)
    if r['decision']=='MODEL_PASS':np.savez_compressed(a.field,delta=D,locked=L,core=core,pairs=pair,affected_parents=np.asarray(r['affected_parents']),pose_state_ids=np.asarray(r['pose_state_ids']))
if __name__=='__main__':main()
