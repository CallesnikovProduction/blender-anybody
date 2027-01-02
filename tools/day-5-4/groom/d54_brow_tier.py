"""Directional rooted brow companion tier on actual native skin; no pigment.
Grows independent smooth arcs in a chart inferred exclusively from old native
brow roots and contour. Old strands, metadata, mats and other layers immutable.
Private caller-owned config specifies art and prospective verification bounds.
"""
from pathlib import Path
import sys,json,hashlib,numpy as np
from mathutils import Vector
for par in Path(__file__).resolve().parents:
    for base in (par/'repo/tools',par/'tools'):
        if (base/'day-5-3/groom/d53_distal_curls.py').is_file():break
    else:continue
    break
else:raise RuntimeError('native helpers unavailable')
sys.path.insert(0,str(base/'day-5-3/groom'))
from d53_distal_curls import carriers,role_data,KEYS,choose,sha,stats,_read,boxes,roots_and_swept,FACE,active_context,native_inputs,opacity_context,frame,coverage,projection
from d39_brow_infill import _guard
from d39_lash_transport import _probe
from itertools import product
import bpy

def get(s,p,k):return s.objects[p+' | '+k+' • strand groom']
def array_sig(A):return {k:sha(v)for k,v in A.items()}
def config(c):return json.loads(Path(c).read_text())if isinstance(c,(str,Path))else dict(c)
def local_chart(P,A,side):
    I=A['d33_side'][:,0]==side;t=A['d33_along'][I,0];q=P[I].astype(float)*1000;sg=float(np.sign(np.median(q[:,0,0])))
    x=sg*q[:,0,0];z=q[:,0,2];u=np.linspace(.025,.975,39)
    xx=[];zz=[]
    for a in u:
        j=np.argsort(abs(t-a))[:max(18,int(len(t)*.075))]
        xx.append(np.median(x[j]));zz.append(np.quantile(z[j],[.36,.62,.82,.96]))
    # Local native shaft envelope from sampled segments, no photographed points.
    v=(q[:,:-1,None,:]*(1-np.arange(5)[None,None,:,None]/4)+q[:,1:,None,:]*(np.arange(5)[None,None,:,None]/4)).reshape(-1,3)
    a=np.arange(x.min(),(sg*v[:,0]).max()+.2,.35);e=[]
    for b in a:
        jj=np.argsort(abs(sg*v[:,0]-b))[:max(80,int(len(v)*.014))]
        e.append(np.quantile(v[jj,2],.984))
    return I,sg,u,np.asarray(xx),np.asarray(zz),a,np.asarray(e),x,z

def straight_exit(face,skin,eyes,p,r):
    if _guard(p,r,face,skin,eyes,0.)is None:return False
    for a in p[1:]:
        q,n,_,_=face.nearest(Vector(a));n=n if n.y<=0 else -n
        if (Vector(a)-q).dot(n)<=0:return False
    return True

def generate(P,R,A,F,S,E,c):
    rng=np.random.default_rng(int(c['seed']));K=P.shape[1];rad0=R[:,0]*1000
    Q=[];W=[];meta={k:[]for k in A if k not in ('position','radius')};reports=[]
    for side in (0,1):
        I,sg,u,xchart,zchart,ex,ez,xold,zold=local_chart(P,A,side)
        keep=int(c['added_per_side']);points=np.column_stack((xold,zold));accepted=[];reject={}
        def decline(k):reject[k]=reject.get(k,0)+1
        # Stratify along chart into unequally weighted local tufts; random
        # fine membership is correlated by tuft, not independent noisy points.
        edges=np.asarray(c['along_edges']);weights=np.asarray(c['along_weights'],float);n=weights/weights.sum()*keep;quota=np.floor(n).astype(int)
        quota[np.argsort(-(n-quota))[:keep-quota.sum()]]+=1
        for group,(ta,tb,num)in enumerate(zip(edges[:-1],edges[1:],quota)):
          success=0
          for _ in range(int(c['attempts_per_group'])):
            if success>=num:break
            t=rng.uniform(ta,tb);xx=float(np.interp(t,u,xchart)+rng.uniform(-.32,.32))
            Z=np.array([np.interp(t,u,zchart[:,i])for i in range(4)])
            # Upper plume strands are long enough to soften the contour, but
            # interspersed middle peers add body without extending the tail.
            crest=rng.random()<c['crest_fraction'];m=float(np.clip((t-.05)/.33,0.,1.));endfade=float(np.clip((.78-t)/.18,0.,1.))
            rank=rng.uniform(.0,1.);zz=float((Z[2]+(Z[3]-Z[2])*rank+.15*endfade)if crest else Z[0]+(Z[2]-Z[0])*rank)
            root=np.array([xx,zz]);sep=float(np.linalg.norm(points-root,axis=1).min())
            if accepted:sep=min(sep,float(np.linalg.norm(np.asarray(accepted)-root,axis=1).min()))
            if sep<c['min_root_spacing_mm']:decline('root_spacing');continue
            medial=np.exp(-((t-.07)/.21)**2);arch=np.exp(-((t-.46)/.24)**2);groupflow=.45*np.sin(2.2*group+.77*side)+.22*np.cos(3.1*group)
            # The hair grows up medially, diagonally in the body, and more
            # horizontally outward at the tail. Individual directions vary.
            dx=(1.2+3.25*m)*(1-.37*(1-endfade))*(.91+.18*rank)+groupflow+.38*rng.uniform(-1,1)
            dx=max(.75,dx);ext=(rng.uniform(*c['crest_rise_mm'])*endfade if crest else rng.uniform(-1.35,-.25))
            targ=float(np.interp(xx+dx,ex,ez)+ext);rise=targ-zz
            # Real growing comb arcs: reject near-vertical spikes, backward
            # crossovers and length beyond the original native distribution.
            if not (.28<=rise<=c['max_z_rise_mm'])or np.degrees(np.arctan2(rise,dx))>c['max_comb_angle_deg']:decline('direction');continue
            if crest and (xx+dx)>np.quantile(xold,.83):decline('tail');continue
            hit=F.ray(sg*xx*.001,zz*.001)
            if hit is None:decline('root_ray');continue
            p,n,tri,_=hit
            if n.y>-.38:decline('surface_graze');continue
            inset=float(c['inset_mm']*.001);rbase=float(rng.uniform(*c['root_radius_mm'])*(0.89+0.11*m))
            if not rad0.min()<=rbase<=rad0.max():decline('radius');continue
            r=(rbase*(1-.92*np.linspace(0,1,K)**1.48)*.001).astype('<f4')
            pp=np.empty((K,3),dtype='<f4');pp[0]=p-n*inset;good=True;loft=rng.uniform(*c['loft_mm'])
            for j in range(1,K):
                v=j/(K-1)
                # Moderate early vertical growth, tips bend into neighboring
                # outward flow, with softly varying silhouette heights.
                X=xx+dx*(.60*v+.40*v*v);Zt=zz+rise*(1.35*v-.35*v*v)+(.23+groupflow*.13)*np.sin(np.pi*v)
                h=F.ray(sg*X*.001,Zt*.001)
                if h is None or h[1].y>-.35:good=False;break
                clear=(c['normal_clearance_mm']+loft*np.sin(np.pi*v)**.8+.035*v)*.001
                pp[j]=(sg*X*.001,float(h[0].y)-clear/max(-float(h[1].y),.40),Zt*.001)
            if not good:decline('shaft_ray');continue
            L=float(np.linalg.norm(np.diff(pp.astype(float),axis=0),axis=1).sum()*1000)
            if not c['arc_mm'][0]<=L<=c['arc_mm'][1]:decline('arc');continue
            tr,ba,ins=F.attachment(p,n,tri,inset)
            # BVH intersection and its rounded plane point need not replay
            # exactly from a stored float32 barycentric triple. Construct
            # the root from that actual native attribute representation.
            B=np.asarray(ba,dtype='<f4');I0=np.float32(ins);T0=F.V[F.T[tr]]
            n0=np.cross(T0[1]-T0[0],T0[2]-T0[0]);n0/=np.linalg.norm(n0)
            if n0[1]>0:n0=-n0
            pp[0]=B@T0-n0*I0
            if not straight_exit(F,S,E,pp,r):decline('physical');continue
            m0={'d33_attach_triangle':[tr],'d33_attach_bary':ba,'d33_attach_inset':[ins],'d33_along':[t],'d33_side':[side],'d33_region':[3],'d33_group':[group]}
            assert set(m0)==set(meta)
            Q.append(pp);W.append(r)
            for k in m0:meta[k].append(m0[k])
            accepted.append(root);success+=1
          if success!=num:raise RuntimeError(('declared tuft quota not feasible',side,group,num,success,reject))
        assert len(accepted)==keep
        reports.append({'side':side,'new_curves':keep,'tuft_quota':quota.tolist(),'rejected':reject})
        print('D54_TIER_GENERATED',reports[-1],flush=True)
    Q=np.asarray(Q,dtype='<f4');W=np.asarray(W,dtype='<f4');a={k:np.asarray(v,dtype=A[k].dtype)for k,v in meta.items()}
    return Q,W,a,reports

def visible_gate(P,R,Q,W,oldA,S,scalp,c):
    report=[]
    side=oldA['d33_side'][:,0]
    for az in (0,-35,35):
        B=frame(az,0);rows=[]
        for si in (0,1):
            I=side==si;J=np.arange(len(Q))//(len(Q)//2)==si
            g,d,h=projection(S,np.concatenate((P[I],Q[J])),B,c['projection_step_mm']*.001,margin=.0016)
            # Real skin depth; exclude cells covered by unchanged scalp.
            _,old,_=coverage((P[I],R[I]),B,g,d,d,h,h)
            _,new,_=coverage((Q[J],W[J]),B,g,d,d,h,h)
            _,veil,_=coverage(scalp,B,g,d,d,h,h)
            old&=~veil;new&=~veil
            both=old|new
            if not np.any(old):raise RuntimeError('No visible old brow cells')
            gain=float((both.sum()-old.sum())/old.sum());bins=[]
            if az==0:
                pix=np.where(old)[1];sg=np.sign(np.median(P[I,0,0]));lo=np.asarray(g['origin_xy']);X=sg*(lo[0]+g['step']*np.arange(g['nx']))
                vmin,vmax=np.quantile(X[pix],[.02,.98]);edges=np.linspace(vmin,vmax,10)
                for j,(a,b)in enumerate(zip(edges[:-1],edges[1:])):
                    M=(X>=a)&(X<b);z0=np.where(old[:,M])[0];z1=np.where(both[:,M])[0]
                    if len(z0)<8 or len(z1)<8:continue
                    upper=float((np.quantile(z1,.95)-np.quantile(z0,.95))*g['step']*1000);lower=float((z0.min()-z1.min())*g['step']*1000)
                    bins.append({'bin':j,'upper_p95_delta_mm':upper,'lower_added_mm':lower,'qualifies':bool(j<7 and c['upper_delta_mm'][0]<=upper<=c['upper_delta_mm'][1])})
                # Tail and lower boundary must not broaden; allow one grid
                # cell numerical occupancy when old lower bound already exists.
                maxrun=run=0
                for q in bins:
                    run=run+1 if q['qualifies'] else 0;maxrun=max(maxrun,run)
                guard=(maxrun>=c['connected_upper_bins'] and max(x['lower_added_mm']for x in bins)<=c['lower_allow_mm'] and all(x['upper_p95_delta_mm']<=c['tail_allow_mm']for x in bins if x['bin']>=7))
            else:maxrun=None;guard=True
            rows.append({'side':si,'old_visible_cells':int(old.sum()),'new_visible_cells':int(both.sum()),'visible_area_gain':gain,'upper_bins':bins,'connected_upper':maxrun,'front_shape_pass':guard})
        gsum=sum(x['old_visible_cells']for x in rows);ratio=sum(x['new_visible_cells']for x in rows)/gsum-1
        gate=ratio>=c['area_gain_front'if az==0 else'area_gain_oblique'] and all(x['front_shape_pass']for x in rows)
        report.append({'az':az,'visible_area_gain':float(ratio),'sides':rows,'pass':bool(gate)})
        print('D54_BROW_VISIBLE',report[-1],flush=True)
    return report

def check_actual(scene,prefix,Q,W,A,c):
    F,S,E,X=carriers(scene,prefix);physical=_probe(Q,W,F,S,E)
    roots=physical['root_signed_mm'];r={'root_signed_mm':roots,'lost_exit':len(physical['lost']),'axis':len(physical['axis']),'capsule':len(physical['cap']),'skin_sample_mm':physical['min_skin_mm'],'eye_sample_mm':physical['min_eye_mm']}
    if roots[1]>=0 or any(r[k]for k in ('lost_exit','axis','capsule')):return {'physical':r,'decision':'HOLD','reason':'selected physical'}
    p=next(s for s in bpy.data.scenes if s.name.startswith('35 |'));grid=opacity_context(p,'D48');ctx=active_context(native_inputs(scene,prefix),grid)
    op=[]
    for az,el,side,B,g,m,d in ctx:
        vis=m>0;_,v,_=coverage((Q,W),B,g,d,d,vis,vis)
        a={'view':[az,el,side],'added_ap':int((v&vis).sum()),'added_ip':int((v&(m>=2)).sum()),'pupil':int((v&(m==3)).sum())}
        op.append(a);print('D54_BROW_OPAQUE',a,flush=True)
    if any(a[k]for a in op for k in ('added_ap','added_ip','pupil')):return {'physical':r,'opacity':op,'decision':'HOLD','reason':'eye occlusion'}
    choose(scene);K=scene.objects[prefix+' | '+FACE].data.shape_keys.key_blocks;keep=tuple(K[k].value for k in KEYS);ek='E24 | Designed eyelid depth';keepe=K[ek].value
    assert keep==(1.,0.,0.)and K['D33 | Upper cranial volume • posterior balance'].value==1.
    selected=role_data(scene,prefix);V,T=selected[FACE];host=A['d33_attach_triangle'][:,0];base=V[T[host]]
    n=np.cross(base[:,1]-base[:,0],base[:,2]-base[:,0]);n/=np.linalg.norm(n,axis=1,keepdims=True);n[n[:,1]>0]*=-1
    rr=(base*A['d33_attach_bary'][:,:,None]).sum(1)-n*A['d33_attach_inset']
    err=float(np.linalg.norm(rr-Q[:,0],axis=1).max()*1000);assert err<.0001
    states=[]
    try:
      for n,p,a,e in [(*x,keepe)for x in product((0.,.5,1.),repeat=3)]+[(1.,0.,0.,e)for e in (0.,.5,1.)]:
        for k,v in zip(KEYS,(n,p,a)):K[k].value=v
        K[ek].value=e;here=role_data(scene,prefix);v,t=here[FACE];same=np.array_equal(t,T)and np.array_equal(v[t[host]],base)
        bx,mm=boxes(selected,here);FF,SS,EE,XX=carriers(scene,prefix);row=roots_and_swept('Brows',Q,W,FF,SS,EE,XX,bx)
        states.append({'state':[n,p,a,e],'native_hosts_exact':bool(same),'changed':mm,'new_tier':row})
        if not same or any(row[k]for k in ('bad_roots','lost_exit','axis','capsule')):return {'decision':'HOLD','reason':'inherited static physical/host','states':states,'physical':r,'opacity':op}
    finally:
      for k,v in zip(KEYS,keep):K[k].value=v
      K[ek].value=keepe;choose(scene)
    return {'decision':'PASS','physical':r,'opacity':op,'states':states,'attachment_replay_max_mm':err,'carrier_hashes':X.marks}

def add_verified(o,P,R,N,A,Q,W,M):
    d=o.data;assert d.users==1 and len(o.users_scene)==1 and not o.modifiers and d.surface is None
    mat=tuple(d.materials)
    d.add_curves([int(N[0])]*len(Q))
    payload={k:np.concatenate((v,Q.reshape(-1,3)if k=='position'else W.reshape(-1,1)if k=='radius'else M[k]),axis=0)for k,v in A.items()}
    for k,x in payload.items():
        d.attributes[k].data.foreach_set('vector'if x.shape[1]==3 else'value',x.ravel())
    d.update_tag()
    p,r,n,a=_read(o);assert tuple(d.materials)==mat and np.array_equal(p,np.concatenate((P,Q)))and np.array_equal(r,np.concatenate((R,W)))and all(np.array_equal(a[k],v)for k,v in payload.items())
    return array_sig(a)
def apply_brow_tier(scene,prefix,config_data,payload_path=None,exact_preflight=None):
    c=config(config_data);choose(scene);o=get(scene,prefix,'Brows');P,R,N,A=_read(o)
    assert array_sig(A)==c['source_brow_attrs'] and len(P)==c['old_count']
    scalp=_read(get(scene,prefix,'Scalp'));lash=_read(get(scene,prefix,'Lashes'));F,S,E,X=carriers(scene,prefix)
    if exact_preflight is None:Q,W,M,creation=generate(P,R,A,F,S,E,c)
    else:
        path,expected=exact_preflight
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected
        a=np.load(path,allow_pickle=False);Q,W=a['P'],a['R'];M={k:a[k]for k in A if k not in ('position','radius')}
        assert len(Q)==2*c['added_per_side']and Q.shape[1:]==P.shape[1:]and all(straight_exit(F,S,E,p,r)for p,r in zip(Q,W))
        creation={'exact_native_root_custody_diagnostic_sha':expected,'no_shaft_or_recipe_change':True}
    vis=visible_gate(P,R,Q,W,A,S,scalp[:2],c)
    rep={'source_brow_attrs':array_sig(A),'source_scalp_attrs':array_sig(scalp[3]),'source_lash_attrs':array_sig(lash[3]),'creation':creation,'visible':vis,'new_curves':len(Q),'new_arc_mm':stats(np.linalg.norm(np.diff(Q.astype(float),axis=1),axis=2).sum(1)*1000)}
    if not all(v['pass']for v in vis):return rep|{'decision':'HOLD','reason':'prospective visible area/edge'}
    r=check_actual(scene,prefix,Q,W,M,c);rep.update(r)
    if rep['decision']!='PASS':return rep
    rep['target_brow_attrs']=add_verified(o,P,R,N,A,Q,W,M)
    if payload_path is not None:np.savez_compressed(payload_path,P=Q,R=W,**M)
    assert array_sig(_read(get(scene,prefix,'Scalp'))[3])==rep['source_scalp_attrs']and array_sig(_read(get(scene,prefix,'Lashes'))[3])==rep['source_lash_attrs']
    return rep
