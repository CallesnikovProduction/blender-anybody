"""Static native brow/lash fibre flow, not skin paint or count inflation.

The separate public callables preserve actual roots and native attachments.
Curves grow in model-space from the prior actual carrier. Artistic and
coverage settings are explicit; private configs and inputs remain outside Git.
"""
from __future__ import annotations
import json,sys,hashlib
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
for p in Path(__file__).resolve().parents:
    for q in (p/'tools',p/'repo'/'tools'):
        if (q/'day-3-9/groom/d39_brow_infill.py').is_file():
            for z in ('day-3-4/groom','day-3-3/groom','day-3-9/groom','day-3-2/groom','day-4-4/groom'):sys.path.insert(0,str(q/z))
            break
    else:continue
    break
else:raise RuntimeError('Native model helpers unavailable')
from d34_layered_hair import Carrier,ROLES,FACE,SUPPORT,choose,stats,sha,smooth
from d39_brow_infill import _read,_guard
from d39_lash_transport import _probe
from d33_facial_groom import Surface
from d32_aperture_groom_probe import mesh,frame,grid_for,coverage
LAYERS=('Brows','Lashes')
VIEWS=((0,0),(-35,0),(35,0),(-63,0),(72,1))
def config(c):return json.loads(Path(c).read_text())if isinstance(c,(str,Path))else dict(c)
def obj(s,p,n):return s.objects[p+' | '+n]
def actual_surfaces(scene,prefix):
    choose(scene);roles=tuple(k for k in ROLES if prefix+' | '+k in scene.objects)
    return Surface([obj(scene,prefix,FACE)]),Carrier([obj(scene,prefix,k)for k in roles if k in ROLES[:5]]),Carrier([obj(scene,prefix,k)for k in ROLES[5:]]),Carrier([obj(scene,prefix,k)for k in roles]),roles
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-14)
def local_rank(t,side,z):
    row=np.empty(len(t))
    for k in np.unique(side):
        I=np.flatnonzero(side==k)
        for i in I:
            J=I[abs(t[I]-t[i])<.09]
            if len(J)<12:J=I[np.argsort(abs(t[I]-t[i]))[:24]]
            row[i]=(np.count_nonzero(z[J]<z[i])+.5*np.count_nonzero(z[J]==z[i]))/len(J)
    return row
def taper_bound(old,new,pin=3):
    r=new.copy();r[:,:pin]=old[:,:pin]
    # The base and the fine actual tip remain exactly the old native radius.
    r[:,-1]=old[:,-1]
    return r
def brow_design(P,R,A,F,c):
    q=P.astype(float);r=R.astype(float);K=P.shape[1];t=A['d33_along'][:,0].astype(float);side=A['d33_side'][:,0];sg=np.sign(P[:,0,0]);assert set(side)=={0,1}
    h=local_rank(t,side,q[:,0,2]);tri=A['d33_attach_triangle'][:,0];T=F.V[F.T[tri]];normal=unit(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]));normal[normal[:,1]>0]*=-1
    # Correlated groups plus small within-tuft individual variation, not per-point noise.
    rng=np.random.default_rng(int(c['seed']));jitter=rng.uniform(-1,1,len(P));ft=np.floor(14*(t+.012*np.sin(7*t))).astype(int);tuft=.57*np.sin(1.71*ft+.43*side)+.43*np.cos(2.31*ft+.19)
    medial=1-smooth((t-.08)/.25);body=smooth((t-.05)/.16)*(1-smooth((t-.65)/.28));tail=smooth((t-.68)/.25);upper=smooth((h-.58)/.37)
    angle=(c['medial_turn_deg']*medial+c['body_turn_deg']*body*(.45+.70*(1-h)))*(1-.70*tail)
    angle+=c['tuft_turn_deg']*tuft*(.3+.7*body)+c['fine_turn_deg']*jitter*(.65+.35*medial)
    # Upper-edge fine wisps feather rather than expanding into a stamped solid edge.
    angle*=1-.24*upper
    length=1+c['body_length_gain']*body*(.55+.45*(1-upper))+.065*tuft*body+.035*jitter-.085*upper*medial-.055*tail
    anchor=q[:,2].copy();u=np.clip((np.arange(K)-2)/(K-3),0,1);e=smooth(u);bend=e**.83
    dx=sg[:,None]*(q[:,:,0]-anchor[:,None,0]);dz=q[:,:,2]-anchor[:,None,2];th=np.deg2rad(angle[:,None])*bend[None,:];sc=1+(length-1)[:,None]*e[None,:];co=np.cos(th);si=np.sin(th)
    q[:,:,0]=anchor[:,None,0]+sg[:,None]*sc*(dx*co-dz*si)
    q[:,:,2]=anchor[:,None,2]+sc*(dx*si+dz*co)
    # Real lifted shafts create soft root-to-tip depth, not a flat pigment block.
    loft=(c['medial_loft_mm']*medial+c['body_loft_mm']*body*(.62+.38*(1-upper)))*(.78+.18*tuft+.13*jitter)*(1-.70*tail)
    arch=(np.sin(np.pi*u)**1.35+c['tip_loft_ratio']*e)
    q+=normal[:,None,:]*(loft[:,None,None]*.001*arch[None,:,None])
    depth_replayed=0
    if c.get('surface_relative',False):
        # Causal correction after a physical attenuation HOLD: preserve each
        # actual old shaft's anterior clearance relative to local native skin,
        # along the SAME proposed x/z tuft trajectory; no new root projection.
        # This follows the curved forehead instead of rotating shafts into it.
        for i in range(len(P)):
            for j in range(3,K):
                a=F.ray(float(P[i,j,0]),float(P[i,j,2]));b=F.ray(float(q[i,j,0]),float(q[i,j,2]))
                assert a is not None and b is not None,('no native anterior brow witness',i,j)
                clearance=float(a[0].y-P[i,j,1])
                assert clearance>0,('existing brow behind anterior skin',i,j,clearance)
                # Same planned loft projected onto anterior direction. Root
                # controls and the x/z hairstyle/radius proposals are unchanged.
                q[i,j,1]=float(b[0].y)-clearance-max(0.,-float(normal[i,1]))*loft[i]*.001*arch[j]
                depth_replayed+=1
        print('D48_BROW_SURFACE_RELATIVE',depth_replayed,flush=True)
    # Thin edge wisps and stronger internal hairs; taper remains monotone.
    gain=(c['body_radius_gain']*body*(.63+.37*(1-upper))+.045*tuft+.055*jitter-c['edge_radius_reduce']*upper*medial)*(1-.70*tail)
    r*=1+gain[:,None]*(np.sin(np.pi*u)**1.20)[None,:]
    r=taper_bound(R,r)
    for j in range(3,K-1):r[:,j]=np.minimum(r[:,j],r[:,j-1])
    q[:,:3]=P[:,:3];r[:,:3]=R[:,:3]
    return q.astype('<f4'),r.astype('<f4'),{'row_rank':h,'along':t,'turn_deg':angle,'upper_region':upper,'body':body,'medial':medial}
def lash_design(P,R,A,F,c):
    q=P.astype(float);r=R.astype(float);K=P.shape[1];t=A['d33_along'][:,0].astype(float);side=A['d33_side'][:,0];reg=A['d33_region'][:,0];group=A['d33_group'][:,0];sg=np.sign(P[:,0,0]);up=reg==1;assert set(reg)=={1,2}
    rng=np.random.default_rng(int(c['seed']));jitter=rng.uniform(-1,1,len(P));rank=np.zeros(len(P));core=np.zeros(len(P),bool);vary=np.zeros(len(P))
    for si in (0,1):
        for band in (1,2):
            for g in np.unique(group[(side==si)&(reg==band)]):
                I=np.flatnonzero((side==si)&(reg==band)&(group==g));J=I[np.argsort(t[I],kind='stable')];rank[J]=np.linspace(-1,1,len(J))if len(J)>1 else 0
                C=I[np.argsort(R[I,0],kind='stable')[-max(1,int(round(len(I)*.28))):]];core[C]=True
                vary[I]=.60*np.sin(1.79*g+.31*si)+.40*np.cos(2.31*g-.27*band)
    u=np.clip((np.arange(K)-2)/(K-3),0,1);e=smooth(u);arch=np.sin(np.pi*u)**1.3;mid=(np.sin(np.pi*t)**.85);outer=smooth((t-.73)/.23);midweight=mid*(1-.58*outer)
    # Interleaved main arcs and shorter satellites in each actual rooted family.
    # Soft outermost taper bears less weight than the fuller middle fan.
    len_gain=np.where(up,c['upper_core_length_gain']*midweight*core+c['upper_sat_length_gain']*midweight*(~core)+.035*vary*mid+.035*jitter-c['outer_length_reduce']*outer,
                      c['lower_length_gain']*mid*(.32+.68*core)+.022*jitter)
    anchor=q[:,2].copy();q=anchor[:,None,:]+(q-anchor[:,None,:])*(1+len_gain[:,None,None]*e[None,:,None])
    lift=c['upper_core_lift_mm']*midweight*core+c['upper_sat_lift_mm']*midweight*(~core)+.13*vary*mid+.09*jitter
    z=np.where(up,lift-c['outer_relax_mm']*outer,-c['lower_drop_mm']*mid*(.65+.35*core))
    q[:,:,2]+=.001*z[:,None]*e[None,:]
    lx=np.where(up,c['upper_fan_mm']*(.45+.55*mid)*rank*(.70+.30*abs(vary))-c['outer_lateral_reduce_mm']*outer,
                c['lower_fan_mm']*rank*mid)
    q[:,:,0]+=.001*sg[:,None]*lx[:,None]*e[None,:]**1.25
    bow=np.where(up,c['upper_bow_mm']*midweight*(.60+.40*core),c['lower_bow_mm']*mid)
    q[:,:,1]-=.001*bow[:,None]*arch[None,:]
    # Outer curve's existing distal hook is relaxed only by a small continuous
    # second-difference step, without replacing the root or creating an opaque strip.
    before=q.copy();J=max(3,K-6)
    for j in range(J,K-1):
        env=smooth((j-J+1)/(K-J));gain=c['outer_smooth']*outer*up*env
        q[:,j]+=gain[:,None]*(.5*(before[:,j-1]+before[:,j+1])-before[:,j])
    gain=np.where(up,c['upper_core_radius_gain']*midweight*core+c['upper_sat_radius_gain']*midweight*(~core)-c['outer_radius_reduce']*outer+.045*jitter,
                  c['lower_radius_gain']*mid*core-.035*(~core)+.024*jitter)
    r*=1+gain[:,None]*arch[None,:];r=taper_bound(R,r)
    q[:,:3]=P[:,:3];r[:,:3]=R[:,:3]
    return q.astype('<f4'),r.astype('<f4'),{'along':t,'region':reg,'core':core,'midweight':midweight,'outer':outer}
def signed_clear(face,p):
    for pt in p[3:]:
        h,n,_,_=face.nearest(Vector(pt));n=n if n.y<=0 else -n
        if (Vector(pt)-h).dot(n)<=0:return False
    return True
def physical_candidate(P,R,T,Q,F,S,E,c,layer):
    old=P.copy();result=P.copy();rad=R.copy();factors=np.zeros(len(P));bad=[]
    L0=np.linalg.norm(np.diff(P.astype(float),axis=1),axis=2).sum(1)
    for i,(p,r)in enumerate(zip(P,R)):
        if i%400==0:print('D48_CLEARANCE',layer,i,len(P),flush=True)
        for a in map(float,c['strengths']):
            v=(p+a*(T[i]-p)).astype('<f4');rho=(r+a*(Q[i]-r)).astype('<f4')
            if np.linalg.norm(v-p,axis=1).max()*1000>c['max_motion_mm']+.0001:continue
            ratio=np.linalg.norm(np.diff(v.astype(float),axis=0),axis=1).sum()/L0[i]
            if not(c['arc_ratio_min']<=ratio<=c['arc_ratio_max']):continue
            if _guard(v,rho,F,S,E,0.)is None:continue
            if not signed_clear(F,v):continue
            result[i]=v;rad[i]=rho;factors[i]=a;break
        else:bad.append(i)
    p0=_probe(P,R,F,S,E);p1=_probe(result,rad,F,S,E)
    rep={'root_signed_mm':list(p1['root_signed_mm']),'lost_exit':len(p1['lost']),'axis':len(p1['axis']),'capsule':len(p1['cap']),'axis_examples':sorted(p1['axis'])[:20],'capsule_examples':sorted(p1['cap'])[:20],'baseline_axis':len(p0['axis']),'baseline_capsule':len(p0['cap']),'minimum_sampled_skin_margin_mm':p1['min_skin_mm'],'minimum_sampled_eye_margin_mm':p1['min_eye_mm'],'unresolved':bad[:30]}
    okay=not(bad or p0['axis']or p0['cap']or p1['lost']or p1['axis']or p1['cap']) and p1['root_signed_mm'][1]<0
    assert np.array_equal(old[:,:3],result[:,:3]) and np.array_equal(R[:,:3],rad[:,:3]) and np.array_equal(R[:,-1],rad[:,-1])
    return result,rad,factors,rep,bool(okay)
def opacity_context(scene,prefix):
    # Both actual active opaque shell exteriors; do not use inactive old pupil/iris geometry.
    choose(scene);V=[];T=[];F=[];sideverts={}
    for role in ROLES[:5]:
        if prefix+' | '+role not in scene.objects:continue
        v,t=mesh(obj(scene,prefix,role));T.extend(t+len(V));V.extend(v);F.extend([None]*len(t))
    for side in 'RL':
        subv=[]
        for role in ('Scleral volume','Corneal shell'):
            o=obj(scene,prefix,role+' '+side);v,t=mesh(o);d=o.data;d.calc_loop_triangles()
            if role=='Corneal shell':t=t[np.array([d.polygons[q.polygon_index].material_index==0 for q in d.loop_triangles])]
            A=[]
            for field in ('EyeCoord','IrisRadius','PupilRadius','Anterior'):
                a=d.attributes['D41_'+field];x=np.empty((len(v),3)if field=='EyeCoord'else len(v),np.float32);a.data.foreach_get('vector'if field=='EyeCoord'else'value',x.ravel());A.append(x)
            T.extend(t+len(V));V.extend(v);F.extend([(side,tuple(int(i)for i in tri),A)for tri in t]);subv.extend(v)
        sideverts[side]=np.asarray(subv)
    V=np.asarray(V);T=np.asarray(T);tree=BVHTree.FromPolygons(V,T,all_triangles=True);rows=[]
    for az,el in VIEWS:
        B=frame(az,el);r,u,d=B.T;D=Vector(-d);front=float(np.max(V@d)+.05);base=Vector(d*front)
        for side in 'RL':
            g=grid_for(sideverts[side],B,.00012,.0025);lo=np.asarray(g['origin_xy']);H,W=g['ny'],g['nx'];step=g['step'];depth=np.full((H,W),-np.inf);m=np.zeros((H,W),np.int8)
            for j in range(H):
                row=base+Vector(u*(lo[1]+j*step))
                for i in range(W):
                    h,_,ix,_=tree.ray_cast(row+Vector(r*(lo[0]+i*step)),D,1.)
                    if h is None or F[ix] is None or F[ix][0]!=side:continue
                    _s,tri,fields=F[ix];vv=V[T[ix]];a,b=vv[1]-vv[0],vv[2]-vv[0];p=np.asarray(h)-vv[0];aa=a@a;ab=a@b;bb=b@b;ap=a@p;bp=b@p;den=aa*bb-ab*ab
                    if den<=1e-26:continue
                    w1=(bb*ap-ab*bp)/den;w2=(aa*bp-ab*ap)/den;w=np.array([1-w1-w2,w1,w2]);Q,I,P,an=[w@x[list(tri)]for x in fields];rad=np.linalg.norm(Q);m[j,i]=3 if an>.5 and rad<=P+.00010 else (2 if an>.5 and rad<=I+.00010 else 1);depth[j,i]=np.asarray(h)@d
            rows.append((az,el,side,B,g,m,depth));print('D48_OPAQUE_GRID',az,el,side,int((m>0).sum()),int((m>=2).sum()),int((m==3).sum()),flush=True)
    return rows
def opacity_gate(P,R,Q,S,context,c,layer):
    rep=[];okay=True
    for az,el,side,B,g,m,d in context:
        vis=m>0;ip=m>=2;pupil=m==3
        _,old,_=coverage((P,R),B,g,d,d,vis,vis);_,new,_=coverage((Q,S),B,g,d,d,vis,vis)
        ap=int(vis.sum());nIP=int(ip.sum());added_ap=int((new&~old&vis).sum());added_IP=int((new&~old&ip).sum());pup=int((new&pupil).sum())
        ap_limit=max(int(c['aperture_added_floor']),int(np.floor(c['aperture_added_fraction']*ap)));ip_limit=max(int(c['ip_added_floor']),int(np.floor(c['ip_added_fraction']*nIP)))
        row={'view':[az,el,side],'aperture_samples':ap,'ip_samples':nIP,'old_new_covered_ap':[int((old&vis).sum()),int((new&vis).sum())],'old_new_covered_ip':[int((old&ip).sum()),int((new&ip).sum())],'added_ap':added_ap,'added_ip':added_IP,'new_pupil':pup,'ap_budget':ap_limit,'ip_budget':ip_limit,'pass':not pup and added_ap<=ap_limit and added_IP<=ip_limit};okay&=row['pass'];rep.append(row);print('D48_OPAQUE_LAYER',layer,row,flush=True)
    return rep,bool(okay)
def design_report(P,R,Q,S,aux,factors,c,layer):
    L0=np.linalg.norm(np.diff(P.astype(float),axis=1),axis=2).sum(1);L1=np.linalg.norm(np.diff(Q.astype(float),axis=1),axis=2).sum(1);shift=np.linalg.norm(Q-P,axis=2)*1000
    h={'count':len(P),'changed':int(np.any(Q!=P,axis=(1,2)).sum()),'root_first3_exact':bool(np.array_equal(Q[:,:3],P[:,:3])and np.array_equal(S[:,:3],R[:,:3])),'max_move_mm':float(shift.max()),'median_max_move_mm':float(np.median(shift.max(1))),'strength_counts':{str(x):int((factors==x).sum())for x in np.unique(factors)},'arc_ratio':stats(L1/L0),'mid_radius_ratio':stats((S[:,S.shape[1]//2])/R[:,R.shape[1]//2]),'position_sha256':sha(Q),'radius_sha256':sha(S),'old_position_sha256':sha(P),'old_radius_sha256':sha(R)}
    if layer=='Brows':
        body=aux['body']>.65;med=aux['medial']>.55;h['body_median_tip_z_delta_mm']=float(np.median((Q[body,-1,2]-P[body,-1,2])*1000));h['medial_median_tip_z_delta_mm']=float(np.median((Q[med,-1,2]-P[med,-1,2])*1000));h['body_median_mid_loft_mm']=float(np.median((P[body,P.shape[1]//2,1]-Q[body,Q.shape[1]//2,1])*1000));good=(factors>=.5).mean()>=c['min_strength_fraction'] and h['body_median_tip_z_delta_mm']>=c['min_body_tip_z_mm'] and h['median_max_move_mm']>=c['min_median_motion_mm']
    else:
        reg=aux['region'];mid=(reg==1)&(aux['midweight']>.65);outer=(reg==1)&(aux['outer']>.65);h['upper_mid_median_tip_z_delta_mm']=float(np.median((Q[mid,-1,2]-P[mid,-1,2])*1000));h['outer_median_arc_ratio']=float(np.median((L1/L0)[outer]));h['upper_lower_arc_ratio']={str(k):stats((L1/L0)[reg==k])for k in (1,2)};h['upper_mid_median_max_motion_mm']=float(np.median(shift[mid].max(1)));good=(factors[reg==1]>=.5).mean()>=c['min_strength_fraction'] and (factors[reg==2]>=.5).mean()>=c['min_strength_fraction'] and h['upper_mid_median_tip_z_delta_mm']>=c['min_mid_tip_z_mm'] and h['outer_median_arc_ratio']<=c['max_outer_arc_ratio'] and h['upper_mid_median_max_motion_mm']>=c['min_median_motion_mm']
    return h,bool(good)
def apply_layer(scene,prefix,config_data,layer,opaque=None):
    c=config(config_data);choose(scene);o=obj(scene,prefix,layer+' • strand groom');d=o.data;assert d.users==1 and len(o.users_scene)==1 and o.parent is None and not o.modifiers and not o.animation_data and d.surface is None
    F,S,E,X,roles=actual_surfaces(scene,prefix);P,R,N,A=_read(o);old_mat=tuple((x.link,x.material.name if x.material else None)for x in o.material_slots)
    target,radius,aux=(brow_design(P,R,A,F,c)if layer=='Brows'else lash_design(P,R,A,F,c))
    q,r,f,pr,physical=physical_candidate(P,R,target,radius,F,S,E,c,layer);sh,style=design_report(P,R,q,r,aux,f,c,layer)
    if opaque is None:opaque=opacity_context(scene,prefix)
    op,opt=opacity_gate(P,R,q,r,opaque,c,layer)
    result={'decision':'PASS'if physical and style and opt else 'HOLD','layer':layer,'physical_pass':physical,'style_diagnostic_pass':style,'opacity_pass':opt,'style':sh,'physical':pr,'opacity':op,'carrier_mesh_hashes':X.marks,'native_material_unchanged':old_mat,'limits':'Editable native control polylines, static selected anatomy; conservative max-radius physical and native opaque ray cells; not hair-hair, exact spline/dynamics, calibrated likeness or material colour.'}
    print('D48_LAYER_RESULT',layer,result['decision'],sh,pr,flush=True)
    if result['decision']!='PASS':return result
    d.attributes['position'].data.foreach_set('vector',q.reshape(-1,3).ravel());d.attributes['radius'].data.foreach_set('value',r.ravel());d.update_tag();p,rr,N2,A2=_read(o);assert np.array_equal(p,q) and np.array_equal(rr,r) and np.array_equal(N,N2) and set(A)==set(A2) and all(np.array_equal(A[x],A2[x])for x in A if x not in ('position','radius'));assert old_mat==tuple((x.link,x.material.name if x.material else None)for x in o.material_slots)
    return result
def apply_brow_style(scene,prefix,config,opaque=None):return apply_layer(scene,prefix,config,'Brows',opaque)
def apply_lash_style(scene,prefix,config,opaque=None):return apply_layer(scene,prefix,config,'Lashes',opaque)
