"""A rooted, guide-based face-framing rebuild. No pigment, head or lash edit.
Private guide waypoints and frozen native family ID payload are inputs.
Fixed proximal controls, exact individual segment lengths; collision constraints
during routing, not an after-the-fact global offset. Native static only."""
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
from d49_visibility_groom import frontmost,edge_shift,component
from d45_hierarchical_groom import projection
from d46_rail_groom import raster,compare
from d34_layered_hair import Carrier,ROLES,FACE,contacts
from d33_facial_groom import Surface
from d32_aperture_groom_probe import mesh,frame,coverage
from d48_facial_flow import opacity_context
from d49_active_eye import native_inputs,active_context
from d39_brow_infill import _read
from d44_style_static_guard import boxes,roots_and_swept
import bpy
EYES=('Ocular outer envelope R','Ocular outer envelope L')
LAYERS=('Scalp','Brows','Lashes')
KEYS=('D36 | Neutral tissue continuity','D36 | Gentle purse • static pose','D48 | Alar-cheek soft tissue articulation')
def cfg(c):return json.loads(Path(c).read_text())if isinstance(c,(str,Path))else dict(c)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-14)
def ease(x):x=np.clip(x,0.,1.);return x*x*(3-2*x)
def hermite(points,k):
    """Position explicit independent guide anchors at native control stations."""
    x=np.asarray([i for i,p in points],float);y=np.asarray([p for i,p in points],float);assert x[0]==0 and x[-1]==k-1 and np.all(np.diff(x)>0)
    m=np.empty_like(y);m[0]=(y[1]-y[0])/(x[1]-x[0]);m[-1]=(y[-1]-y[-2])/(x[-1]-x[-2]);m[1:-1]=(y[2:]-y[:-2])/(x[2:,None]-x[:-2,None])
    out=[]
    for j in range(k):
        i=min(len(x)-2,max(0,np.searchsorted(x,j,side='right')-1));h=x[i+1]-x[i];t=(j-x[i])/h
        out.append((2*t**3-3*t*t+1)*y[i]+(t**3-2*t*t+t)*h*m[i]+(-2*t**3+3*t*t)*y[i+1]+(t**3-t*t)*h*m[i+1])
    return np.asarray(out)
def tangents(G):return norm(np.r_[G[1:2]-G[:1],G[2:]-G[:-2],G[-1:]-G[-2:-1]])
def rot_between(a,b):
    """The minimal proper rotation taking old tangent to new tangent."""
    a=norm(a);b=norm(b);v=np.cross(a,b);cs=float(np.clip(a@b,-1,1));ss=float(v@v)
    if ss<1e-14:
        if cs>0:return np.eye(3)
        q=norm(np.cross(a,[1,0,0]if abs(a[0])<.8 else [0,1,0]));return 2*np.outer(q,q)-np.eye(3)
    x,y,z=v;K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+K+K@K*((1-cs)/ss)
def parent_families(P,host,T,score,rear,c):
    # Verify deterministic same actual foremost connected root family.
    votes=(score>0).sum(0);root=P[:,0];W=float(np.ptp(root[:,0]));xc=float(np.median(root[:,0]));lab=np.zeros(len(P),np.int32)
    for sd in (-1,1):
        sign=sd*(root[:,0]-xc)>0;e=sign&(P[:,-1,1]<c['visible_end_y'])&(root[:,1]<c['visible_root_y'])&(root[:,2]>c['visible_root_z'])&(votes>=2)&~rear
        hp=np.unique(host[e]);weights={int(k):int(score[:,e&(host==k)].sum())for k in hp};g=component(hp,weights,T)
        q=sign&(P[:,-1,1]<c['family_end_y'])&np.isin(host,g)&~rear
        near=q&(sd*(root[:,0]-xc)<W*c['lead_root_width'])&(root[:,1]<c['lead_root_y'])
        lab[near]=1 if sd==-1 else 3;lab[q&~near]=2 if sd==-1 else 4
        print('D52_FAMILY',sd,len(g),int(q.sum()),int(near.sum()),int((q&e).sum()),int((near&e).sum()),flush=True)
    assert not np.any(lab[rear]);return lab
def guide_targets(P,labels,c):
    K=P.shape[1];targets=P.astype(float).copy();guide_rows={}
    for k,stations in c['guides'].items():
        k=int(k);I=np.flatnonzero(labels==k);assert len(I)>0;old=np.median(P[I].astype(float),axis=0)
        # Input anchors are in model-mm, generic explicit configuration. The
        # first two guide anchors are the actual old family stations, preserving
        # positional transition before the deliberate downstream path.
        points=[(0,old[0]),(2,old[2])]+[(int(j),np.asarray(x,float)*.001)for j,x in stations]
        G=hermite(points,K);t0=tangents(old);t1=tangents(G);rot=np.array([rot_between(a,b)for a,b in zip(t0,t1)])
        delta=P[I].astype(float)-old[None,:,:]
        # Keep actual measured child spacing, no collapse to guide. Rotate
        # offset in local transported frame; longitudinal component follows
        # the new guide and each individual segment later retains its length.
        off=np.einsum('nkj,kij->nki',delta,rot)
        goal=G[None,:,:]+off
        a=ease((np.arange(K)-2)/c['blend_controls'])
        # Full proximal pin, smooth blend into the reconstructed route.
        targets[I]=P[I].astype(float)*(1-a[None,:,None])+goal*a[None,:,None]
        targets[I,:3]=P[I,:3]
        guide_rows[k]={'count':len(I),'old_centerline_mm':(old*1000).tolist(),'new_centerline_mm':(G*1000).tolist(),'offset_length_max_error_mm':float(np.max(abs(np.linalg.norm(delta,axis=2)-np.linalg.norm(off,axis=2)))*1000)}
    return targets,guide_rows
def signed_normal(X,p):
    x=Vector(p);h,n,_,d=X.tree.find_nearest(x);sg=(x-h).dot(n)
    return np.asarray(n,float),float(sg),float(d)
def capsule(X,a,b,r):
    # Uniform exact segment constraints; axis and max-radius adaptive proof.
    # The endpoint sign catches fully contained segments that a ray can miss.
    n,s,d=signed_normal(X,b)
    if s<=0:return False
    return not X.hit(a,b)and X.capsule(a,b,r)
def route_one(p,r,target,F,X,config):
    """Safe length-exact route, rooted fixed first3. Deterministic directional
    cone search at each new point. A failed route is never partially installed."""
    q=p.astype(float).copy();P=q.copy();L=np.linalg.norm(np.diff(P,axis=0),axis=1);K=len(P);steered=0;max_turn=0.
    for j in range(3,K):
        prev=q[j-1];before=norm(prev-q[j-2]);old_dir=norm(P[j]-P[j-1]);aim=target[j].copy()
        # Foremost desired route remains on the real anterior face side when
        # crossing the projected forehead, not through the cheek/brow. A
        # local skin ray is a planning hint only; capsule is the hard proof.
        if aim[1]<config['anterior_hint_y']:
            h=F.ray(float(aim[0]),float(aim[2]))
            if h is not None:aim[1]=min(aim[1],float(h[0].y)-config['anterior_buffer_mm']*.001)
        target_dir=norm(aim-prev);lim=np.deg2rad(config['max_step_turn_deg']);old_turn=np.arccos(np.clip(norm(P[j-1]-P[j-2])@old_dir,-1,1));limit=max(lim,old_turn+np.deg2rad(8.));maxangle=np.deg2rad(config['max_original_direction_deg'])
        # Center from target, then local exterior tangent cone. The selected
        # move is the closest admissible actual direction to the desired
        # guide: no random search and no after-the-fact global attenuation.
        def valid_dir(v):
            if np.linalg.norm(v)<1e-10:return None
            v=norm(v)
            if before@v<np.cos(limit)-1e-8 or old_dir@v<np.cos(maxangle)-1e-8:return None
            pt=prev+L[j-1]*v
            if np.linalg.norm(pt-P[j])*1000>config['max_motion_mm']+.0001:return None
            return pt if capsule(X,prev,pt,float(max(r[j-1:j+1]))) else None
        direct=valid_dir(target_dir)
        if direct is not None: pt=direct
        else:
            steered+=1
            test=prev+L[j-1]*target_dir;n,s,d=signed_normal(X,test);nm,*_=signed_normal(X,(test+prev)*.5);npv,*_=signed_normal(X,prev)
            outward=norm(n+nm+npv)
            # A fixed finite cone includes original and previous tangents
            # plus minimal directed outward rotations; at the scalp root
            # this effectively follows surface tangents with positive margin.
            raw=[old_dir,before,target_dir*.7+before*.3,target_dir*.65+old_dir*.35]
            for alpha in (.12,.25,.45,.70,1.0,1.5):
                raw.extend((target_dir+alpha*outward,target_dir+alpha*n,target_dir+alpha*nm,
                            target_dir+alpha*outward+.25*old_dir,target_dir+alpha*outward+.25*before))
            for v in (target_dir,old_dir,before):
                # Proper tangent-plane steer, both sides, outward offset.
                tangent=np.cross(outward,v)
                if np.linalg.norm(tangent)>1e-8:
                    tangent=norm(tangent)
                    for a in (.18,.36,.65):raw.extend((v+a*tangent+.22*outward,v-a*tangent+.22*outward))
            # If guide turns beyond local allowable direction, clamp to the
            # allowed existing tangent cone rather than snap path.
            for v in list(raw):
                v=norm(v);cs=np.clip(v@before,-1,1)
                if cs<np.cos(limit):
                    perp=v-before*cs
                    if np.linalg.norm(perp)>1e-8:raw.append(before*np.cos(limit)+norm(perp)*np.sin(limit))
            order=sorted(raw,key=lambda v:-(norm(v)@target_dir+.20*(norm(v)@before)))
            pt=None
            for v in order:
                pt=valid_dir(v)
                if pt is not None:break
            if pt is None:return None,{'blocked_control':j,'steered_steps':steered}
        q[j]=pt
        max_turn=max(max_turn,float(np.degrees(np.arccos(np.clip(before@norm(pt-prev),-1,1)))))
    out=q.astype('<f4');assert np.array_equal(out[:3],p[:3])
    if abs(np.linalg.norm(np.diff(out.astype(float),axis=0),axis=1).sum()-L.sum())*1000>=.001:return None,{'blocked_control':-1,'steered_steps':steered}
    ax,cap=contacts(out,r,X)
    if ax or cap:return None,{'blocked_control':-2,'axis':ax,'capsule':cap,'steered_steps':steered}
    return out,{'steered_steps':steered,'max_turn_deg':max_turn}
def skin_roles(scene,p):return tuple(k for k in ROLES[:5]if p+' | '+k in scene.objects)
def geo(scene,p):
    choose(scene);return {k:mesh(scene.objects[p+' | '+k])for k in skin_roles(scene,p)+EYES}
def carriers(scene,p):
    choose(scene);a=[scene.objects[p+' | '+k]for k in skin_roles(scene,p)];b=[scene.objects[p+' | '+k]for k in EYES];return Surface([a[0]]),Carrier(a),Carrier(b),Carrier(a+b)
def build(scene,prefix,config_data,cache_dir,diagnostic_only=False):
    c=cfg(config_data);o,P,R,N,A=native(scene,prefix);F,S,E,X=carriers(scene,prefix);V,T=mesh(scene.objects[prefix+' | '+FACE]);w=Path(cache_dir);assert sha(P)==c['source_position_sha']and sha(R)==c['source_radius_sha'];assert digest(w/'groups.private.npz')==c['group_file_sha']
    g=np.load(w/'groups.private.npz',allow_pickle=False);lab=parent_families(P,A['d33_attach_triangle'][:,0],T,g['scores'],g['rear'],c);assert np.array_equal(lab,g['labels'])
    target,guide_rows=guide_targets(P,lab,c);Q=P.copy();blocked=[];routed=[];active=np.isin(lab,list(map(int,c['guides'])));route_report={}
    for i in np.flatnonzero(active):
        j,d=route_one(P[i],R[i],target[i],F,X,c)
        if j is None:blocked.append(int(i));route_report[int(i)]=d
        else:Q[i]=j;routed.append(int(i));route_report[int(i)]=d
        if (len(blocked)+len(routed))%400==0:print('D52_ROUTE_PROGRESS',len(routed),len(blocked),flush=True)
    moved=np.linalg.norm(Q-P,axis=2)*1000;changed=np.any(Q!=P,axis=(1,2));arc=np.linalg.norm(np.diff(Q.astype(float),axis=1),axis=2).sum(1);oldarc=np.linalg.norm(np.diff(P.astype(float),axis=1),axis=2).sum(1);assert np.array_equal(Q[:,:3],P[:,:3])and np.array_equal(Q[g['rear']],P[g['rear']])
    report={'decision':'HOLD','source_position_sha':sha(P),'position_sha':sha(Q),'radius_sha':sha(R),'changed':int(changed.sum()),'max_motion_mm':float(moved.max()),'arc_error_mm':float(np.max(abs(arc-oldarc))*1000),'blocked_route_count':len(blocked),'blocked_examples':[(i,route_report[i])for i in blocked[:20]],'guide_curves':guide_rows,'route_families':{str(i):{'assigned':int((lab==i).sum()),'changed':int((changed&(lab==i)).sum()),'median_move_mm':float(np.median(moved[lab==i].max(1)))}for i in range(1,5)},'carrier_mesh_hashes':X.marks}
    print('D52_ROUTE_REPORT',{k:v for k,v in report.items()if k not in ('guide_curves','carrier_mesh_hashes')},flush=True)
    # No invisible acceptance: actual foremost native capsule leading-edge.
    # The ordinary edge cells use frozen identical source skin/depth grids.
    edges=[];origin=np.array([np.median(P[:,0,0]),.5*(np.quantile(P[:,0,1],.1)+np.quantile(P[:,0,1],.9)),0.])
    for i,(az,el) in enumerate(c['ordinary_views']):
        x=np.load(w/f'view-{i}.private.npz');grid={'origin_xy':x['origin'].tolist(),'step':float(x['step']),'nx':int(x['nx']),'ny':int(x['ny'])};old=x['winner'];d=x['depth'];h=x['hit'];B=frame(az,el);new,_=frontmost(Q,R,B,grid,d,h)
        q=edge_shift(old,new,h,grid,B,changed&(lab==1),origin,-1,np.asarray(c['edge_z_mm'])*.001,c);edges.append({'view':[az,el],**q});print('D52_VISIBLE_EDGE',az,q,flush=True)
    report['visible_edges']=edges
    visible=sum(x['pass']for x in edges)>=c['min_ordinary_qualifying_views']
    retained=1-len(blocked)/max(1,int(active.sum()));report['route_retention']=retained
    report['visible_gate_pass']=bool(visible)
    if retained<c['min_route_retention']or report['arc_error_mm']>=.001:
        report['reason']='construction preflight';return report,None
    if not visible:
        report['reason']='visibility gate HOLD'
        if not diagnostic_only:return report,None
    return report,(Q,R,N,A,lab)
def validate_and_apply(scene,prefix,config_data,cache_dir,preflight=None,diagnostic_only=False):
    c=cfg(config_data);o,P,R0,N0,A0=native(scene,prefix)
    if preflight is None:
        rep,payload=build(scene,prefix,c,cache_dir,diagnostic_only=diagnostic_only)
        if payload is None:return rep
        Q,R,N,A,lab=payload
    else:
        path,report_path=map(Path,preflight);rep=json.loads(report_path.read_text());p=np.load(path,allow_pickle=False)
        Q,R,lab=p['P'],p['R'],p['labels'];N,A=N0,A0
        assert sha(P)==rep['source_position_sha'] and sha(Q)==rep['position_sha'] and sha(R)==rep['radius_sha'] and np.array_equal(R,R0) and np.array_equal(Q[:,:3],P[:,:3])
        assert rep['route_retention']>=c['min_route_retention'] and sum(x['pass']for x in rep['visible_edges'])>=c['min_ordinary_qualifying_views'] and rep['arc_error_mm']<.001 and 'reason' not in rep
    F,S,E,X=carriers(scene,prefix);assert X.marks==rep['carrier_mesh_hashes']
    # Actual selected complete native physical (not only changed fibres).
    roots=[];lost=[];bad=[];ax=[];cap=[]
    for i,(p,r)in enumerate(zip(Q,R)):
        sg,*_=S.sign(p[0]);roots.append(sg*1000)
        if not -.001<=sg<=.0001:bad.append(i)
        if not S.hit(p[0],p[1]):lost.append(i)
        if E.hit(p[0],p[1]):ax.append((i,0))
        if not E.capsule(p[0],p[1],float(max(r[:2]))):cap.append((i,0))
        a,b=contacts(p,r,X);ax.extend((i,j)for j in a);cap.extend((i,j)for j in b)
        if i%4000==0:print('D52_FULL_PHYSICAL_PROGRESS',i,len(Q),flush=True)
    rep['physical']={'root_signed_mm':stats(roots),'bad_roots':len(bad),'lost_exit':len(lost),'axis':len(ax),'capsule':len(cap),'examples':[ax[:10],cap[:10]]};print('D52_FULL_PHYSICAL',rep['physical'],flush=True)
    if bad or lost or ax or cap:return rep|{'reason':'physical failure'}
    # Current active exterior, inherited old legacy grid only as fixed coordinates.
    source=next(s for s in bpy.data.scenes if s.name.startswith('35 |'));grids=opacity_context(source,'D48');ctx=active_context(native_inputs(scene,prefix),grids);op=[]
    other={k:_read(scene.objects[prefix+' | '+k+' • strand groom'])for k in ('Brows','Lashes')}
    for az,el,side,B,g,m,d in ctx:
        vis=m>0;ip=m>=2;pu=m==3;_,a,_=coverage((P,R),B,g,d,d,vis,vis);_,b,_=coverage((Q,R),B,g,d,d,vis,vis)
        row={'view':[az,el,side],'added_ap':int((b&~a&vis).sum()),'added_ip':int((b&~a&ip).sum()),'pupil':int((b&pu).sum())}
        for k in other:
            _,w,_=coverage(other[k][:2],B,g,d,d,vis,vis);row[k+'_pupil']=int((w&pu).sum())
        row['pass']=not any(row[k]for k in row if k not in ('view','pass'));op.append(row);print('D52_OPAQUE',row,flush=True)
    rep['opacity']=op
    if not all(x['pass']for x in op):return rep|{'reason':'opacity'}
    # Actual native brow visible footprint, not only the eye aperture.
    # Compare frontmost skin-visible brow depth to scalp depth, all 5 distinct
    # model view directions (ten eye grids share the same camera directions).
    br,rad=other['Brows'][:2];brow_rows=[]
    for az,el in sorted(set((x[0],x[1])for x in ctx)):
        B=frame(az,el);g,d,h=projection(S,br,B,.00045,margin=.003);f,z=frontmost(br,rad,B,g,d,h);old,od=frontmost(P,R,B,g,d,h);new,nd=frontmost(Q,R,B,g,d,h)
        v=f>=0;before=v&(old>=0)&(od>z+1e-8);after=v&(new>=0)&(nd>z+1e-8)
        row={'view':[az,el],'visible_brow_cells':int(v.sum()),'old_new_covered':[int(before.sum()),int(after.sum())],'added':int((after&~before).sum())};brow_rows.append(row);print('D52_BROW_OCCLUSION',row,flush=True)
        if row['added']:return rep|{'reason':'new brow occlusion','brow_coverage':brow_rows}
    rep['brow_coverage']=brow_rows
    # Strict actual rear coverage, frozen cameras and fine native capsule rays.
    rr=[]
    for az,el in c['rear_views']:
        B=frame(az,el);g,d,h=projection(S,P,B,c['fine_step'],margin=c['max_motion_mm']*.001+.015);a,v,_=raster(P,R,B,g,d,h);b,x,_=raster(Q,R,B,g,d,h);r,_=compare(a,v,b,x,h,c)
        z=np.asarray(g['origin_xy'])[1]+g['step']*np.arange(g['ny']);new_scalp=int((v&~x&h&(z[:,None]>.0)).sum());r['newly_exposed_upper_skin']=new_scalp;r['pass']=bool(r['pass']and new_scalp==0);rr.append({'view':[az,el],**r});print('D52_REAR',rr[-1],flush=True)
    rep['rear']=rr
    if not all(x['pass']for x in rr):return rep|{'reason':'rear coverage'}
    # Actual inherited 27 N1/purse/relief compatible states plus E24 standalone
    # zero/.5/1. D33 crown historical toggle other than selected1 has
    # inherited unbound roots and is deliberately not a supported pose.
    from itertools import product
    choose(scene);K=scene.objects[prefix+' | '+FACE].data.shape_keys.key_blocks;keep=tuple(K[k].value for k in KEYS);ek='E24 | Designed eyelid depth';keepe=K[ek].value;assert keep==(1.,0.,0.);assert K['D33 | Upper cranial volume • posterior balance'].value==1.
    selected=geo(scene,prefix);states=[];hosts=np.unique(A['d33_attach_triangle'][:,0]);V,T=selected[FACE]
    try:
        for n,p,a,e in [(*x,keepe)for x in product((0.,.5,1.),repeat=3)]+[(1.,0.,0.,e)for e in (0.,.5,1.)]:
            for k,val in zip(KEYS,(n,p,a)):K[k].value=val
            K[ek].value=e;here=geo(scene,prefix);v,t=here[FACE];assert np.array_equal(t,T)and np.array_equal(v[t[hosts]],V[T[hosts]])
            bx,mm=boxes(selected,here);FF,SS,EE,XX=carriers(scene,prefix);r=roots_and_swept('Scalp',Q,R,FF,SS,EE,XX,bx);states.append({'state':[n,p,a,e],'changed':mm,'scalp':r});print('D52_STATIC',states[-1],flush=True)
            if any(r[k]for k in ('bad_roots','lost_exit','axis','capsule')):return rep|{'reason':'inherited static physical','states':states}
    finally:
        for k,v in zip(KEYS,keep):K[k].value=v
        K[ek].value=keepe;choose(scene)
    rep['states']=states
    assert np.array_equal(R,R0)and np.array_equal(N,N0)and all(np.array_equal(A[k],A0[k])for k in A)
    o.data.attributes['position'].data.foreach_set('vector',Q.reshape(-1,3).ravel());o.data.update_tag();p,r,n,a=_read(o);assert np.array_equal(p,Q)and np.array_equal(r,R)and np.array_equal(n,N)and all(np.array_equal(a[k],A[k])for k in A if k!='position')
    rep['decision']='DIAGNOSTIC_ONLY' if diagnostic_only and not rep['visible_gate_pass'] else 'PASS';rep['limits']='Actual native static curves, exact root/first3/radii/arc, directed guide-transported offsets and explicit surface constrained capsule routing. No dynamic D33 unbound shape, optical radiance or individual resemblance claim.'
    return rep
