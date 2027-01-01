"""Static distal lock reconstruction in intrinsic unit-tangent space.
Preserve native root/crown/temple, all shaft attributes, exact individual
segment lengths and posterior veil. Private group/guide and frozen ray inputs
are caller-owned. No lighting, face, shader or eye geometry mutation."""
from pathlib import Path
import sys,json,hashlib,numpy as np
from mathutils import Vector
for parent in Path(__file__).resolve().parents:
    for base in (parent/'repo/tools',parent/'tools'):
        if (base/'day-4-9/groom/d49_visibility_groom.py').is_file():break
    else:continue
    break
else:raise RuntimeError('audited model helpers unavailable')
for z in ('day-4-9/groom','day-4-8/groom','day-4-6/groom','day-4-5/groom','day-4-4/groom','day-3-9/groom','day-3-4/groom','day-3-3/groom','day-3-2/groom'):sys.path.insert(0,str(base/z))
from d49_flow_hair import native,choose,sha,stats
from d49_visibility_groom import frontmost,component
from d45_hierarchical_groom import projection
from d46_rail_groom import raster,compare
from d34_layered_hair import Carrier,ROLES,FACE,contacts
from d32_aperture_groom_probe import mesh,frame,coverage
from d48_facial_flow import opacity_context
from d49_active_eye import native_inputs,active_context
from d39_brow_infill import _read
from d33_facial_groom import Surface
from d44_style_static_guard import boxes,roots_and_swept
import bpy
EYES=('Ocular outer envelope R','Ocular outer envelope L')
KEYS=('D36 | Neutral tissue continuity','D36 | Gentle purse • static pose','D48 | Alar-cheek soft tissue articulation')
def cfg(c):return json.loads(Path(c).read_text())if isinstance(c,(str,Path))else dict(c)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-14)
def smooth(t):t=np.clip(t,0.,1.);return t*t*(3-2*t)
def smooth_interp(x,y,t):
    x=np.asarray(x,float);y=np.asarray(y,float);t=np.asarray(t,float);k=np.clip(np.searchsorted(x,t,side='right')-1,0,len(x)-2);f=smooth((t-x[k])/(x[k+1]-x[k]));return y[k]*(1-f)+y[k+1]*f
def rot_between(a,b):
    a=norm(a);b=norm(b);v=np.cross(a,b);cs=float(np.clip(a@b,-1,1));ss=float(v@v)
    if ss<1e-14:
        if cs>0:return np.eye(3)
        q=norm(np.cross(a,[1,0,0]if abs(a[0])<.8 else [0,1,0]));return 2*np.outer(q,q)-np.eye(3)
    x,y,z=v;K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+K+K@K*((1-cs)/ss)
def role_data(scene,p):
    choose(scene);sr=tuple(k for k in ROLES[:5]if p+' | '+k in scene.objects)
    return {k:mesh(scene.objects[p+' | '+k])for k in sr+EYES}
def carriers(scene,p):
    choose(scene);a=[scene.objects[p+' | '+k]for k in ROLES[:5]if p+' | '+k in scene.objects];e=[scene.objects[p+' | '+k]for k in EYES];return Surface([a[0]]),Carrier(a),Carrier(e),Carrier(a+e)
def target_group(P,lab,pivot,key,conf):
    """Derive observed native family mean tangent by fractional *arc*, then
    choose independent coherent angular curvature law, NOT target positions.
    The proper rotation is applied to each old tangent; child angular order
    and existing differences survive rather than snapping to one centerline."""
    I=np.flatnonzero(lab==key);S=np.linspace(0,1,33);tracks=[]
    for i in I:
        p=P[i,pivot[i]:].astype(float);d=np.diff(p,axis=0);L=np.linalg.norm(d,axis=1);t=(np.cumsum(L)-.5*L)/L.sum();T=norm(d)
        tracks.append(np.column_stack([np.interp(S,t,T[:,k])for k in range(3)]))
    base=norm(np.median(tracks,axis=0));side=-1 if key in (1,2)else 1;rad=np.array([side,0.,0.]);front=np.array([0.,-1.,0.]);down=np.array([0.,0.,-1.])
    C=conf['families'][str(key)];x=np.asarray(C['stations'],float);th=np.deg2rad(smooth_interp(x,C['radial_deg'],S));ph=np.deg2rad(smooth_interp(x,C['anterior_deg'],S));ideal=np.sin(th)[:,None]*np.cos(ph)[:,None]*rad+np.sin(ph)[:,None]*front+np.cos(th)[:,None]*np.cos(ph)[:,None]*down
    blend=smooth(S/conf['angular_blend_fraction']);desired=norm(base*(1-blend[:,None])+ideal*blend[:,None])
    return S,base,desired
def desired_for(p,station,guide):
    S,old,new=guide;d=np.diff(p[station:].astype(float),axis=0);L=np.linalg.norm(d,axis=1);t=(np.cumsum(L)-.5*L)/L.sum();u=norm(d)
    src=norm(np.column_stack([np.interp(t,S,old[:,k])for k in range(3)]));dest=norm(np.column_stack([np.interp(t,S,new[:,k])for k in range(3)]))
    return np.einsum('nij,nj->ni',np.asarray([rot_between(a,b)for a,b in zip(src,dest)]),u)
def signed_normal(X,p):
    x=Vector(p);q,n,_,d=X.tree.find_nearest(x);return np.asarray(n,float),float((x-q).dot(n)),float(d)
def keepout_boxes(ctx,brows):
    """Conservative actual fixed projected aperture rectangles, not desired
    photographic eye positions. Reject any newly routed segment whose
    max-radius projection reaches a full aperture or brow rectangle."""
    out=[]
    for az,el,side,B,g,m,d in ctx:
        lo=np.asarray(g['origin_xy']);hi=lo+float(g['step'])*np.array([g['nx']-1,g['ny']-1]);out.append((B,lo,hi))
    for az,el in {(x[0],x[1])for x in ctx}:
        B=frame(az,el);a=brows.reshape(-1,3)@B;out.append((B,a[:,:2].min(0),a[:,:2].max(0)))
    return out
def ray_keepout(a,b,r,windows):
    for B,lo,hi in windows:
        x=np.vstack((a,b))@B;mn=x[:,:2].min(0)-r;mx=x[:,:2].max(0)+r
        if np.all(mx>=lo)&np.all(mn<=hi):return False
    return True
def surface_ok(X,a,b,r):
    _,sg,_=signed_normal(X,b)
    return sg>0 and not X.hit(a,b)and X.capsule(a,b,r)
def route(p,r,j0,target,X,windows,c):
    p0=p.astype(float);q=p0.copy();L=np.linalg.norm(np.diff(p0,axis=0),axis=1);steered=0
    for j in range(j0+1,len(p)):
        prev=q[j-1];before=norm(prev-q[j-2]);old=norm(p0[j]-p0[j-1]);aim=norm(target[j-j0-1]);rr=float(max(r[j-1:j+1]))
        # Preserve slow continuous curvature, no upward hook, no sharp new
        # tangent at the unchanged proximal junction.
        oldturn=np.arccos(np.clip(norm(p0[j-1]-p0[j-2])@old,-1,1));lim=max(np.deg2rad(c['max_new_turn_deg']),oldturn+np.deg2rad(6));cl=np.cos(lim)
        def accept(v):
            v=norm(v)
            if v@before<cl or v[2]>-c['minimum_downward_component']:return None
            pt=prev+L[j-1]*v
            if pt[2]>c['changed_z_ceiling']or np.linalg.norm(pt-p0[j])*1000>c['max_motion_mm']+.0001:return None
            if not ray_keepout(prev,pt,rr,windows):return None
            return pt if surface_ok(X,prev,pt,rr)else None
        pt=accept(aim)
        if pt is None:
            steered+=1;trial=prev+L[j-1]*aim;n,*_=signed_normal(X,trial);m,*_=signed_normal(X,(trial+prev)*.5);k,*_=signed_normal(X,prev);out=norm(n+m+k)
            options=[old,before,aim*.75+old*.25,aim*.75+before*.25]
            for a in (.12,.25,.45,.70,1.,1.5):
                options.extend((aim+a*out,aim+a*n,aim+a*m,aim+a*out+.25*old,aim+a*out+.25*before))
            for v in (aim,old,before):
                T=np.cross(out,v)
                if np.linalg.norm(T)>1e-8:
                    T=norm(T)
                    for a in (.20,.40,.65):options.extend((v+a*T+.18*out,v-a*T+.18*out))
            for v in list(options):
                v=norm(v);cs=np.clip(v@before,-1,1)
                if cs<cl:
                    delta=v-before*cs
                    if np.linalg.norm(delta)>1e-8:options.append(before*cl+norm(delta)*np.sin(lim))
            options=sorted(options,key=lambda v:-(norm(v)@aim+.2*(norm(v)@before)))
            for v in options:
                pt=accept(v)
                if pt is not None:break
            if pt is None:return None,{'blocked_control':j,'steered_steps':steered}
        q[j]=pt
    q=q.astype('<f4');assert np.array_equal(q[:j0+1],p[:j0+1])
    er=abs(np.linalg.norm(np.diff(q.astype(float),axis=0),axis=1).sum()-L.sum())*1000
    if er>=.001:return None,{'blocked_control':-1,'arc_error_mm':float(er)}
    a,b=contacts(q,r,X)
    if a or b:return None,{'blocked_control':-2,'axis':a,'capsule':b}
    return q,{'steered_steps':steered,'arc_error_mm':float(er)}
def edge_metric(old,new,g,B,labels,changed,origin,c):
    """Actual visible scalp-fibre screen envelope, including background and
    skin, not maximum vertex motion. Require contiguous same-side/same-edge
    band displacement in two ordinary views with new selected family present."""
    lo=np.asarray(g['origin_xy']);s=g['step'];X=lo[0]+s*np.arange(g['nx']);Z=lo[1]+s*np.arange(g['ny']);center=float(origin@B[:,0]);rows=[];best=0
    for side in (-1,1):
      rad=side*(X-center);want=(labels==1)|(labels==2)if side==-1 else (labels==3)|(labels==4);want&=changed
      for mode,qv in [('inner',c['edge_inner_quantile']),('outer',c['edge_outer_quantile'])]:
        cur=0;last=None;sig=0
        for a in range(0,len(Z),c['edge_band_cells']):
            b=min(len(Z),a+c['edge_band_cells']);z=float(np.mean(Z[a:b]))
            if not c['edge_z_mm'][0]<=z*1000<=c['edge_z_mm'][1]:continue
            M0=(old[a:b]>=0)&(rad[None,:]>=0);M1=(new[a:b]>=0)&(rad[None,:]>=0)
            if M0.sum()<c['min_edge_band_hits']or M1.sum()<c['min_edge_band_hits']:continue
            x=np.where(M0)[1];y=np.where(M1)[1];e0=float(np.quantile(rad[x],qv));e1=float(np.quantile(rad[y],qv));delta=(e1-e0)*1000
            near=M1&(abs(rad[None,:]-e1)<=c['edge_band_width_mm']*.001);f=new[a:b][near];f=f[f>=0];hit=int(want[f].sum())
            ok=abs(delta)>=c['min_connected_shift_mm'] and hit>=c['min_family_edge_hits'];k=a//c['edge_band_cells'];sign=np.sign(delta)
            cur=(cur+1 if last==k-1 and sig==sign else 1)if ok else 0;best=max(best,cur);last=k;sig=sign
            rows.append({'side':side,'edge':mode,'band':k,'z_mm':z*1000,'delta_mm':delta,'new_family_hits':hit,'qualifies':bool(ok)})
    return {'pass':bool(best>=c['min_connected_bands']),'max_connected_bands':int(best),'rows':rows}
def make_inputs(scene,prefix,c,w):
    o,P,R,N,A=native(scene,prefix);assert sha(P)==c['source_position_sha']and sha(R)==c['source_radius_sha'];assert digest(w/'groups.private.npz')==c['groups_sha'];g=np.load(w/'groups.private.npz',allow_pickle=False);lab=g['labels'];pivot=g['pivot'];rear=g['rear']
    assert len(lab)==len(P)and not np.any(lab[rear]);assert np.array_equal(pivot,np.argmax(P[:,:,2]<=c['pivot_z'],axis=1))
    old=next(s for s in bpy.data.scenes if s.name.startswith('35 |'));grid=opacity_context(old,'D48');ctx=active_context(native_inputs(scene,prefix),grid)
    F,S,E,X=carriers(scene,prefix);br=_read(scene.objects[prefix+' | Brows • strand groom']);la=_read(scene.objects[prefix+' | Lashes • strand groom'])
    return o,P,R,N,A,lab,pivot,rear,ctx,F,S,E,X,br,la
def preflight(scene,prefix,config_data,cache_dir):
    c=cfg(config_data);w=Path(cache_dir);o,P,R,N,A,lab,pivot,rear,ctx,F,S,E,X,br,la=make_inputs(scene,prefix,c,w)
    windows=keepout_boxes(ctx,br[0]);Q=P.copy();active=np.isin(lab,[int(k)for k in c['families']]);blocked=[];guide_info={}
    for k in map(int,c['families']):
        guide=target_group(P,lab,pivot,k,c);I=np.flatnonzero(lab==k);guide_info[str(k)]={'assigned':len(I),'old_median_tangents':guide[1].tolist(),'new_median_tangents':guide[2].tolist()}
        count=0
        for i in I:
            t=desired_for(P[i],int(pivot[i]),guide);z,h=route(P[i],R[i],int(pivot[i]),t,X,windows,c)
            if z is None:blocked.append((int(i),h))
            else:Q[i]=z;count+=1
            if (count+len(blocked))%500==0:print('D53_ROUTE_PROGRESS',k,count,len(blocked),flush=True)
        guide_info[str(k)]['routed']=count
    changed=np.any(Q!=P,axis=(1,2));moved=np.linalg.norm(Q-P,axis=2)*1000;arc=np.linalg.norm(np.diff(Q.astype(float),axis=1),axis=2).sum(1);oldarc=np.linalg.norm(np.diff(P.astype(float),axis=1),axis=2).sum(1)
    for i in np.flatnonzero(changed):assert np.array_equal(Q[i,:pivot[i]+1],P[i,:pivot[i]+1])
    assert np.array_equal(Q[rear],P[rear])and np.array_equal(Q[:,:3],P[:,:3])
    ret={str(k):float(np.mean(changed[lab==k]))for k in map(int,c['families'])};rep={'decision':'HOLD','source_position_sha':sha(P),'position_sha':sha(Q),'radius_sha':sha(R),'changed':int(changed.sum()),'max_motion_mm':float(moved.max()),'arc_error_mm':float(np.max(abs(arc-oldarc))*1000),'blocked':len(blocked),'blocked_examples':blocked[:20],'retention':ret,'guide_info':guide_info,'carrier_mesh_hashes':X.marks,'changed_world_z_max_mm':float(Q[np.any(Q!=P,axis=2)][:,2].max()*1000) if changed.any()else None}
    print('D53_ROUTE_RESULT',{k:v for k,v in rep.items()if k not in ('guide_info','carrier_mesh_hashes')},flush=True)
    if min(ret.values(),default=0)<c['min_family_retention']or rep['arc_error_mm']>=.001:return rep,None
    origin=np.array([np.median(P[:,0,0]),.5*(np.quantile(P[:,0,1],.1)+np.quantile(P[:,0,1],.9)),0.]);edges=[]
    for i,(az,el)in enumerate(c['ordinary_views']):
        a=np.load(w/f'view-{i}.private.npz');g={'origin_xy':a['origin'].tolist(),'step':float(a['step']),'nx':int(a['nx']),'ny':int(a['ny'])};B=frame(az,el);new,_=frontmost(Q,R,B,g,a['depth'],a['hit']);r=edge_metric(a['winner'],new,g,B,lab,changed,origin,c);edges.append({'view':[az,el],**r});print('D53_VISIBLE_EDGE',az,r['pass'],r['max_connected_bands'],[(x['side'],x['edge'],round(x['z_mm'],1),round(x['delta_mm'],1),x['new_family_hits'])for x in r['rows']if x['qualifies']],flush=True)
    rep['visible_edges']=edges;rep['visible_gate_pass']=sum(x['pass']for x in edges)>=c['min_ordinary_views']
    if not rep['visible_gate_pass']:return rep,None
    rep['decision']='PREFLIGHT_PASS';return rep,(Q,R,N,A,lab,pivot,ctx,br,la)
def validate_and_apply(scene,prefix,config_data,cache_dir,preflight_payload=None):
    c=cfg(config_data);w=Path(cache_dir);o,P,R,N,A,lab,pivot,rear,ctx,F,S,E,X,br,la=make_inputs(scene,prefix,c,w)
    if preflight_payload is None:
        rep,p=preflight(scene,prefix,c,w)
        if p is None:return rep
        Q=p[0]
    else:
        rep_path,arr_path=map(Path,preflight_payload);rep=json.loads(rep_path.read_text());a=np.load(arr_path,allow_pickle=False);Q=a['P'];assert rep['decision']=='PREFLIGHT_PASS'and sha(Q)==rep['position_sha']and np.array_equal(a['R'],R)and np.array_equal(a['labels'],lab)and np.array_equal(a['pivot'],pivot)
    assert sha(P)==rep['source_position_sha']and X.marks==rep['carrier_mesh_hashes'];changed=np.any(Q!=P,axis=(1,2))
    # Postflight eye and brow: exact active shell fixed actual cells, not just
    # coarse angular windows used by the route planner.
    op=[]
    for az,el,side,B,g,m,d in ctx:
        vis=m>0;ip=m>=2;pu=m==3;_,a,_=coverage((P,R),B,g,d,d,vis,vis);_,b,_=coverage((Q,R),B,g,d,d,vis,vis);row={'view':[az,el,side],'added_ap':int((b&~a&vis).sum()),'added_ip':int((b&~a&ip).sum()),'pupil':int((b&pu).sum())};row['pass']=not any(row[k]for k in ('added_ap','added_ip','pupil'));op.append(row);print('D53_OPAQUE',row,flush=True)
    rep['opacity']=op
    if not all(x['pass']for x in op):return rep|{'decision':'HOLD','reason':'opacity'}
    brows=[]
    for az,el in sorted(set((x[0],x[1])for x in ctx)):
        B=frame(az,el);g,d,h=projection(S,br[0],B,.00045,margin=.003);f,z=frontmost(br[0],br[1],B,g,d,h);a,ad=frontmost(P,R,B,g,d,h);b,bd=frontmost(Q,R,B,g,d,h);v=f>=0;r={'view':[az,el],'visible_brow_cells':int(v.sum()),'new_covered':int((v&(b>=0)&(bd>z+1e-8)&~((a>=0)&(ad>z+1e-8))).sum())};brows.append(r);print('D53_BROW',r,flush=True)
    rep['brow_coverage']=brows
    if any(x['new_covered']for x in brows):return rep|{'decision':'HOLD','reason':'brow opacity'}
    # All actual selected native shaft capsules and roots.
    roots=[];lost=[];bad=[];ax=[];cap=[]
    for i,(p,r)in enumerate(zip(Q,R)):
        sg,*_=S.sign(p[0]);roots.append(sg*1000)
        if not -.001<=sg<=.0001:bad.append(i)
        if not S.hit(p[0],p[1]):lost.append(i)
        if E.hit(p[0],p[1]):ax.append((i,0))
        if not E.capsule(p[0],p[1],float(max(r[:2]))):cap.append((i,0))
        a,b=contacts(p,r,X);ax.extend((i,j)for j in a);cap.extend((i,j)for j in b)
        if i%4000==0:print('D53_FULL_PHYSICAL_PROGRESS',i,flush=True)
    rep['physical']={'root_signed_mm':stats(roots),'bad_roots':len(bad),'lost_exit':len(lost),'axis':len(ax),'capsule':len(cap),'examples':[ax[:10],cap[:10]]};print('D53_FULL_PHYSICAL',rep['physical'],flush=True)
    if bad or lost or ax or cap:return rep|{'decision':'HOLD','reason':'physical failure'}
    rr=[]
    for az,el in c['rear_views']:
        B=frame(az,el);g,d,h=projection(S,P,B,c['fine_step'],margin=c['max_motion_mm']*.001+.015);a,v,_=raster(P,R,B,g,d,h);b,x,_=raster(Q,R,B,g,d,h);r,_=compare(a,v,b,x,h,c)
        z=np.asarray(g['origin_xy'])[1]+g['step']*np.arange(g['ny']);new_scalp=int((v&~x&h&(z[:,None]>.0)).sum());r['newly_exposed_upper_skin']=new_scalp;r['pass']=bool(r['pass']and new_scalp==0);rr.append({'view':[az,el],**r});print('D53_REAR',rr[-1],flush=True)
    rep['rear']=rr
    if not all(x['pass']for x in rr):return rep|{'decision':'HOLD','reason':'rear coverage'}
    # All compatible inherited native states; D33 crown0/.5 remains unbound
    # exactly as source and is excluded from production pose claim.
    from itertools import product
    choose(scene);K=scene.objects[prefix+' | '+FACE].data.shape_keys.key_blocks;keep=tuple(K[k].value for k in KEYS);ek='E24 | Designed eyelid depth';keepe=K[ek].value;assert keep==(1.,0.,0.);assert K['D33 | Upper cranial volume • posterior balance'].value==1.
    selected=role_data(scene,prefix);states=[];hosts=np.unique(A['d33_attach_triangle'][:,0]);V,T=selected[FACE]
    try:
        for n,p,a,e in [(*x,keepe)for x in product((0.,.5,1.),repeat=3)]+[(1.,0.,0.,e)for e in (0.,.5,1.)]:
            for k,val in zip(KEYS,(n,p,a)):K[k].value=val
            K[ek].value=e;here=role_data(scene,prefix);v,t=here[FACE];assert np.array_equal(t,T)and np.array_equal(v[t[hosts]],V[T[hosts]])
            bx,mm=boxes(selected,here);FF,SS,EE,XX=carriers(scene,prefix);row=roots_and_swept('Scalp',Q,R,FF,SS,EE,XX,bx);states.append({'state':[n,p,a,e],'changed':mm,'scalp':row});print('D53_STATIC',states[-1],flush=True)
            if any(row[k]for k in ('bad_roots','lost_exit','axis','capsule')):return rep|{'decision':'HOLD','reason':'inherited static physical','states':states}
    finally:
        for k,v in zip(KEYS,keep):K[k].value=v
        K[ek].value=keepe;choose(scene)
    rep['states']=states
    # Write only native selected scalp position AFTER all model gates; no
    # material, family attr or other component touch.
    assert o.data.users==1 and len(o.users_scene)==1 and not o.modifiers and o.data.surface is None
    o.data.attributes['position'].data.foreach_set('vector',Q.reshape(-1,3).ravel());o.data.update_tag();p,r,n,a=_read(o);assert np.array_equal(p,Q)and np.array_equal(r,R)and np.array_equal(n,N)and all(np.array_equal(a[k],A[k])for k in A if k!='position')
    rep['decision']='PASS';rep['limits']='Editable static native control polylines. Full max-radius selected physical and all compatible inherited state sweeps, fixed actual opaque geometric eye and brow cells, no spline/dynamics/hair-hair nor exact visual resemblance claim.'
    return rep
