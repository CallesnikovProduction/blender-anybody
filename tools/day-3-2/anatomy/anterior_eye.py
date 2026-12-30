"""D32 bounded coupled anterior window study. Native measured topology only.
Reparameterizes the *real* common corneal/scleral boundary in contact-free
meridians, retains transparent closed front/back/collar, and reseats iris tissue.
No shader changes or camera-specific parameters. World metres; anterior -Y."""
import bpy,numpy as np,math,collections
from mathutils import Vector
from mathutils.bvhtree import BVHTree
N=128
ROLES=('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle')
def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-30)
def smooth(x):
    x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))
def world(o):
    return np.array([o.matrix_world@v.co for v in o.data.vertices],float)
def tris(o):
    o.data.calc_loop_triangles();return np.array([tuple(t.vertices) for t in o.data.loop_triangles],int)
def tree(v,f):return BVHTree.FromPolygons(v,f,all_triangles=True)
def pairs(t,u):return set(t.overlap(u))
def face_state(scene,prefix):
    o=scene.objects[prefix+' | FaceFit and folded lid margins'].evaluated_get(bpy.context.evaluated_depsgraph_get())
    return world(o),tris(o)
def sample(R,k,j):
    i=int(np.floor(j));t=j-i
    return (1-t)*R[i,k]+t*R[min(i+1,len(R)-1),k]
def cast_hits(t,p,d,far=.040):
    p=Vector(p);d=Vector(d).normalized();a=p.copy();out=[]
    for _ in range(12):
        q,n,i,dist=t.ray_cast(a,d,far)
        if q is None:break
        out.append(((q-p).dot(d),np.array(q),i));a=q+d*8e-7
    return out
def inside(t,p):
    return len(cast_hits(t,p,(.47,.79,.395),.100))%2
def ringid(ids):return (np.asarray(ids)-1)//N
def contact_locks(T,U,faces,first,last):
    hit=pairs(T,U);ids=np.unique(faces[[i for i,j in hit]].ravel()) if hit else np.array([],int)
    ids=ids[(ids>0)&(ids<last)]
    if first:ids=ids[ids>=first]
    return hit,ids
def native_meridian_field(S,C,Sf,Cf,Ft,config):
    # Only indices of actual skin-contact triangles; no photographic alignment.
    ST=tree(S,Sf);CT=tree(C,Cf)
    h1,ids1=contact_locks(ST,Ft,Sf,1+20*N,1+config['outer_anchor']*N)
    h2,ids2=contact_locks(CT,Ft,Cf,1,len(C)-1)
    lock=np.unique(np.r_[ (ids1-1)%N,(ids2-1)%N ])
    if not len(lock):raise ValueError('No inherited skin contact guard')
    a=np.arange(N);d=np.abs(a[:,None]-lock);dist=np.minimum(d,N-d).min(1)
    # Contact-free meridians only; natural horizontal sectors emerge from the measured lock distribution.
    lo,hi=config['angular_guard_cols']
    shift=config['max_ring_migration']*smooth((dist-lo)/(hi-lo))
    if np.max(shift)<=0:raise ValueError('No permitted optical-window migration')
    R=S[1:-1].reshape(70,N,3);FR=C[1:3457].reshape(27,N,3);BK=C[3585:-1].reshape(27,N,3)[::-1]
    if not np.allclose(FR[-1],R[30],rtol=0,atol=1e-8):raise ValueError('Unexpected exact shared native limbus')
    Q=R.copy();Fs=FR.copy();Bs=BK.copy()
    D=np.array([sample(R,k,30+shift[k])-R[30,k] for k in a])
    # Entire existing globe exterior reparameterized along old piecewise-linear meridian;
    # original outer locus, not a spherical enlargement. Unchanged at anchor and at every locked column.
    anchor=config['outer_anchor']
    for j in range(30,anchor):
        f=1-smooth((j-30)/(anchor-30))
        for k in a:Q[j,k]=sample(R,k,j+shift[k]*f)
    # Retain relative corneal contact collar and blend into actual inner scleral wall.
    for j in range(config['inner_anchor']+1,30):
        f=smooth((j-config['inner_anchor'])/(28-config['inner_anchor']))
        Q[j]=R[j]+f*D
    # Front/back charts receive the same measured displacement; actual thickness vector preserved.
    # Offset has zero derivative at inner chart, and matches outer tangent to the native-meridian continuation.
    j0=config['front_anchor'];count=26-j0
    original_step=FR[-1]-FR[-2]
    for k in a:
        if shift[k]<=1e-12:continue
        tangent=unit(sample(R,k,30+shift[k]+.20)-sample(R,k,30+shift[k]-.20))
        if np.linalg.norm(tangent)<.9:raise ValueError('Invalid migrated exterior tangent')
        wanted=tangent*(np.linalg.norm(original_step[k])+np.linalg.norm(D[k])/count)
        # Blend tangent correction in with actual migration. Never touch unaffected native collar.
        correction=count*(wanted-original_step[k])*smooth(shift[k]/config['max_ring_migration'])
        for j in range(j0+1,27):
            t=(j-j0)/count;h=-4*t**3+7*t**4-3*t**5
            delta=smooth(t)*D[k]+h*correction
            Fs[j,k]+=delta;Bs[j,k]+=delta
    V=S.copy();V[1:-1]=Q.reshape(-1,3)
    W=C.copy();W[1:3457]=Fs.reshape(-1,3);W[3457:3585]+=D;W[3585:-1]=Bs[::-1].reshape(-1,3)
    if np.max(np.linalg.norm(Fs[-1]-Q[30],axis=1))>1e-9:raise ValueError('Broken shared limbal vertex')
    # Protection enforced in world, not inferred from angle labels.
    if np.any(V[ids1]!=S[ids1]) or np.any(W[ids2]!=C[ids2]):raise ValueError('Native skin-contact vertex moved')
    return V,W,D,shift,lock
def seat_iris(I,If,C,Cf,S,Sf,Ft,D,config):
    A=I.reshape(32,N,3);J=A.copy();O=A[0].mean(0);axis=unit(O-A[-1].mean(0));X=unit(np.cross((0.,0.,1.),axis));Z=np.cross(axis,X)
    # Corneal ring and iris ring indexed same angular family; verify angular correspondence using
    # each native geometric ring centroid, rather than presuming relation to a person.
    sclera=S[1:-1].reshape(70,N,3);cornea=C[3329:3457]
    iangles=unit((A[15]-A[15].mean(0))[:,[0,2]]);cangles=unit((cornea-cornea.mean(0))[:,[0,2]])
    if float(np.min(np.sum(iangles*cangles,axis=1)))<.80:raise ValueError('Angular chart mismatch')
    CT=tree(C,Cf);ST=tree(S,Sf)
    # Move the diaphragm only under the real moved optical window: bore unchanged exactly.
    # The inherited rear/front thickness vectors are maintained by paired displacement.
    Rad=D-(D@axis)[:,None]*axis
    for j in range(1,16):
        t=smooth((j-1)/14.)
        J[j]=A[j]+t*Rad;J[31-j]=A[31-j]+t*Rad
    # Determine true posterior glass clearance by rays from back toward optical front.
    # Advance annular iris contour only where its native asymmetric gap is large;
    # preserve bore front and rear exactly, maintain minimum physical chamber.
    off=np.zeros((16,N))
    eps=config['min_chamber_m'];want=config['target_chamber_m'];limit=config['max_annulus_advance_m']
    for j in range(1,15):
        for k,p in enumerate(J[j]):
            q,n,i,d=CT.ray_cast(Vector(p+config['probe_posterior_m']*(-axis)),Vector(axis),.035)
            if q is None:continue
            # First shell face from posterior should be BACK ; actual chart indices checked.
            if np.min(Cf[i])<3585:continue
            gap=float((np.array(q)-p)@axis)
            advance=max(0.,min(limit,gap-want))*smooth(j/4.)
            # A moved chart may instead require a posterior retreat. Explicitly constrain.
            off[j,k]=min(advance,gap-eps)
    # Smooth positive advances, never undo physical clearance retreat. Endpoint (root) handled separately.
    raw=off.copy()
    for _ in range(2):
        avg=(off+np.roll(off,1,axis=1)+np.roll(off,-1,axis=1))/3.
        off[1:15]=np.minimum(raw[1:15],avg[1:15])
    for j in range(1,15):
        J[j]+=off[j,:,None]*axis;J[31-j]+=off[j,:,None]*axis
    # Root radial extension beyond the measured migrated aperture was falsified.
    # Keep the planned peripheral root; construct its true supporting ciliary meridian instead.
    return J.reshape(-1,3),axis,X,Z,np.zeros((N,3)),off,[]
def shape_monotone(a,b,m0,m1,t):
    d=b-a;nz=abs(d)>1e-12
    u=np.divide(m0,d,out=np.zeros_like(d),where=nz)
    v=np.divide(m1,d,out=np.zeros_like(d),where=nz)
    u=np.maximum(u,0);v=np.maximum(v,0)
    sc=np.minimum(1.,3/np.maximum(1e-12,np.sqrt(u*u+v*v)))
    m0=u*sc*d;m1=v*sc*d
    return (2*t**3-3*t*t+1)*a+(t**3-2*t*t+t)*m0+(-2*t**3+3*t*t)*b+(t**3-t*t)*m1
def support_root(S,Sf,I,axis,Ft):
    # Actual anterior root is bounded by the migrated transparent window, not a
    # pigment plate extended to a distant deep shell. Reconnect opaque tissue to it.
    R=S[1:-1].reshape(70,N,3);J=I.reshape(32,N,3);O=J[0].mean(0)
    front,rear=J[15],J[16]
    r=front-O;r-=np.outer(r@axis,axis);r=unit(r)
    thick=float(np.median(np.linalg.norm(front-rear,axis=1)))
    posterior=rear-r*(.48*thick)-axis*(.30*thick)
    anterior=front-r*(.48*thick)+axis*(.16*thick)
    valid=[j for j in range(4,22) if np.min((posterior-R[j])@axis)>=5*thick]
    if not valid:raise ValueError('No true posterior inner-wall anchor')
    k=valid[-1];span=25-k;Q=R.copy()
    m0=(R[k]-R[k-1])*span;m1=(anterior-posterior)*span*.78
    for j in range(k+1,26):Q[j]=shape_monotone(R[k],posterior,m0,m1,(j-k)/span)
    Q[25]=posterior;Q[26]=anterior
    Q[27]=shape_monotone(anterior,R[28],(anterior-posterior)*1.25,(R[28]-R[27])*1.35,.5)
    V=S.copy();V[1:-1]=Q.reshape(-1,3)
    assert np.array_equal(S[1+28*N:],V[1+28*N:])
    # Physical exterior thickness projection: only upstream interior meridian may
    # be damped. Actual migrated collar/seat, skin contact and outer shell are exact.
    old=tree(S,Sf);trial=tree(V,Sf);oldself=nonincident(old,Sf);oldface=pairs(old,Ft)
    ss=nonincident(trial,Sf)-oldself;fs=pairs(trial,Ft)-oldface
    init={'initial_new_self':len(ss),'initial_new_skin':len(fs),'anchor_ring':k,'seat_thickness_mm':thick*1e3}
    ring=(np.median(Sf,axis=1).astype(int)-1)//N
    ext=tree(S,Sf[ring>=28]);allowed=np.zeros(len(S),bool)
    allowed[1+(k+1)*N:1+24*N]=True;ids=np.flatnonzero(allowed)
    delta=V-S;lam=np.ones(len(S))
    def sd(x):
        p,n,i,d=ext.find_nearest(Vector(x))
        return float((Vector(x)-p).dot(n))
    def margin(x):return min(max(0.,-.40*sd(x)),.82*thick)
    for j in ids:
        m=margin(S[j])
        if m<=1e-7 or sd(V[j])<=-m:continue
        lo,hi=0.,1.
        for i in range(18):
            a=.5*(lo+hi)
            if sd(S[j]+a*delta[j])<=-m:lo=a
            else:hi=a
        lam[j]=lo
    def damp(n):
        a=lam[1:-1].reshape(-1,N)
        for i in range(n):
            z=a.copy();z[1:-1]=(a[1:-1]*4+a[:-2]+a[2:]+np.roll(a[1:-1],1,axis=1)+np.roll(a[1:-1],-1,axis=1))/8
            a[:]=np.minimum(a,z);lam[~allowed]=1.
    damp(5)
    candidates=np.flatnonzero((ring>=k)&(ring<=22));checks=np.array([[1/3]*3,[.5,.5,0.],[.5,0.,.5],[0.,.5,.5]])
    before=np.einsum('ij,kjd->kid',checks,S[Sf[candidates]]);thresholds=np.array([[margin(x) for x in t] for t in before])
    passes=[]
    for it in range(8):
        H=S+lam[:,None]*delta;T=tree(H,Sf)
        hits=nonincident(T,Sf)-oldself;skin=pairs(T,Ft)-oldface
        sample=np.einsum('ij,kjd->kid',checks,H[Sf[candidates]])
        broken=[int(candidates[i]) for i,r in enumerate(sample) if any(a>1e-7 and sd(z)>-a for z,a in zip(r,thresholds[i]))]
        passes.append({'iteration':it,'self':len(hits),'skin':len(skin),'margin_fail':len(broken)})
        if not hits and not skin and not broken:break
        bad=set(broken);bad.update(i for i,j in skin)
        for i,j in hits:
            if ring[i]<28:bad.add(i)
            if ring[j]<28:bad.add(j)
        vs=np.unique(Sf[sorted(bad)]) if bad else np.array([],int);edit=[int(i) for i in vs if allowed[i]]
        if not edit:raise ValueError('No lawful support-wall correction for guarded collar/seat')
        lam[edit]*=.78;damp(2)
    H=S+lam[:,None]*delta
    if passes[-1]['self'] or passes[-1]['skin'] or passes[-1]['margin_fail']:raise ValueError('Inner support thickness projection did not converge')
    init.update(passes=passes,limited_vertices=int(np.sum(lam<1)),min_lambda=float(lam.min()),seat_exact=bool(np.array_equal(H[1+24*N:],V[1+24*N:])))
    return H,init
def manifold(v,f):
    E=collections.Counter(tuple(sorted((int(t[i]),int(t[(i+1)%3])))) for t in f for i in range(3))
    D=collections.Counter((int(t[i]),int(t[(i+1)%3])) for t in f for i in range(3))
    a,b,c=v[f].transpose(1,0,2)
    return dict(nonmanifold=sum(x!=2 for x in E.values()),winding_bad=sum(D[(i,j)]!=D[(j,i)] for i,j in E),volume_mm3=float(np.einsum('ij,ij->i',a,np.cross(b,c)).sum()/6*1e9),min_area_mm2=float(np.min(np.linalg.norm(np.cross(b-a,c-a),axis=1))*.5e6))
def nonincident(T,f):
    adj=[set(t) for t in f];return {(i,j) for i,j in T.overlap(T) if i<j and not adj[i]&adj[j]}
def meridian_angle(S,C):
    s=S[1:-1].reshape(70,N,3);c=C[1:3457].reshape(27,N,3)
    u=unit(c[-1]-c[-2]);v=unit(s[31]-s[30])
    return np.degrees(np.arccos(np.clip(np.sum(u*v,axis=1),-1,1)))
def validate(old,new,Ft,config):
    S,C,I,P=[old[n][0] for n in ROLES];Sf,Cf,If,Pf=[old[n][1] for n in ROLES]
    T={n:tree(*old[n]) for n in ROLES};U={n:tree(new[n],old[n][1]) for n in ROLES}
    info={};errors=[]
    for n in ROLES:
        v,f=old[n];q=new[n];u=U[n];t=T[n]
        skin0=pairs(t,Ft);skin=pairs(u,Ft);ss=nonincident(u,f)-nonincident(t,f)
        a=manifold(q,f);a.update(new_self=len(ss),old_skin=len(skin0),new_skin=len(skin),skin_added=len(skin-skin0),skin_removed=len(skin0-skin),max_delta_mm=float(np.max(np.linalg.norm(q-v,axis=1))*1e3))
        info[n]=a
        if a['nonmanifold'] or a['winding_bad'] or a['volume_mm3']<=0 or a['min_area_mm2']<=1e-8 or ss or skin-skin0 or skin0-skin:errors.append(n+' mesh/contact')
    for k,l in (('Corneal shell','Iris diaphragm'),('Corneal shell','Pupil baffle'),('Scleral volume','Pupil baffle'),('Iris diaphragm','Pupil baffle')):
        a=pairs(T[k],T[l]);b=pairs(U[k],U[l]);info[k+' vs '+l]=[len(a),len(b),len(b-a),len(a-b)]
        if b-a or (not a and b):errors.append(k+' vs '+l)
    a=pairs(T['Scleral volume'],T['Corneal shell']);b=pairs(U['Scleral volume'],U['Corneal shell'])
    rings=collections.Counter(int((np.median(Sf[i])-1)//N) for i,j in b)
    info['sclera_cornea']={'old':len(a),'new':len(b),'new_sclera_ring_counts':dict(rings)}
    if not b or any(k not in (27,28,29,30) for k in rings):errors.append('Uncontrolled sclera-cornea overlap')
    a=pairs(T['Scleral volume'],T['Iris diaphragm']);b=pairs(U['Scleral volume'],U['Iris diaphragm'])
    rings=collections.Counter(int(np.median(If[j])//N) for i,j in b)
    info['sclera_iris']={'old':len(a),'new':len(b),'iris_ring_counts':dict(rings),'root_seated':sum(inside(U['Scleral volume'],x) for x in new['Iris diaphragm'][15*N:17*N])}
    if info['sclera_iris']['root_seated']!=256 or any(k not in range(11,21) for k in rings):errors.append('Unseated or excessive iris overlap')
    # Paired material boundary thickness and exact cornea/exterior seam, actual common bore.
    c=new['Corneal shell'];sc=new['Scleral volume'];i=new['Iris diaphragm']
    f=c[1:3457].reshape(27,N,3);b=c[3585:-1].reshape(27,N,3)[::-1];thick=np.linalg.norm(f-b,axis=2)
    seam=np.max(np.linalg.norm(f[-1]-sc[1:-1].reshape(70,N,3)[30],axis=1))
    angles0=meridian_angle(S,C);angles1=meridian_angle(sc,c)
    info['interface']={'seam_max_um':float(seam*1e6),'thickness_mm':np.percentile(thick*1e3,[0,10,50,90,100]).tolist(),'old_angle_max':float(angles0.max()),'new_angle_max':float(angles1.max()),'max_angle_growth':float(np.max(angles1-angles0)),'bore_exact':bool(np.array_equal(i[:N],I[:N]) and np.array_equal(i[-N:],I[-N:]))}
    if seam>1e-8 or thick.min()<config['min_cornea_thickness_m'] or not info['interface']['bore_exact'] or info['interface']['max_angle_growth']>config['max_seam_angle_growth_deg']:errors.append('Optical seam/thickness/axis')
    info['errors']=errors
    return info
def plan(scene,prefix,config):
    F,Ff=face_state(scene,prefix);Ft=tree(F,Ff);ans={}
    for side in 'RL':
        objects={n:scene.objects[prefix+' | '+n+' '+side] for n in ROLES}
        old={n:(world(o),tris(o)) for n,o in objects.items()}
        S,Sf=old['Scleral volume'];C,Cf=old['Corneal shell'];I,If=old['Iris diaphragm'];P,Pf=old['Pupil baffle']
        if (len(S),len(C),len(I),len(P))!=(8962,7042,4096,6402):raise ValueError('Wrong native geometry')
        Sn,Cn,D,shift,lock=native_meridian_field(S,C,Sf,Cf,Ft,config)
        In,axis,X,Z,rd,off,intervals=seat_iris(I,If,Cn,Cf,Sn,Sf,Ft,D,config)
        Sn,guard=support_root(Sn,Sf,In,axis,Ft)
        new=dict(zip(ROLES,(Sn,Cn,In,P.copy())))
        report=validate(old,new,Ft,config)
        report.update(migration_rings=shift.tolist(),max_window_migration_mm=float(np.max(np.linalg.norm(D,axis=1))*1e3),max_root_displacement_mm=float(np.max(np.linalg.norm(rd,axis=1))*1e3),annular_advance_mm=[float(off.min()*1e3),float(off.max()*1e3)],lock_columns=lock.tolist(),support_wall_guard=guard)
        ans[side]=dict(objects=objects,old=old,new=new,report=report,basis=(axis,X,Z))
    return ans
def apply_anterior_eye(scene,prefix='D32',config=None):
    if config is None or not scene.name.startswith('18 |'):raise ValueError('Isolated Scene18/config required')
    w=bpy.context.window;prev=w.scene;w.scene=scene;bpy.context.view_layer.update()
    try:
        A=plan(scene,prefix,config)
        if any(q['report']['errors'] for q in A.values()):raise ValueError({s:q['report'] for s,q in A.items()})
        for side,q in A.items():
            for n,o in q['objects'].items():
                if set(o.users_scene)!={scene} or o.get('D32 anterior window') or o.data.shape_keys:raise ValueError('Shared or previously altered native component')
        for side,q in A.items():
            axis,X,Z=q['basis']
            for n in ROLES[:-1]:
                o=q['objects'][n];old=q['old'][n][0];new=q['new'][n];o.data=o.data.copy()
                inv=o.matrix_world.inverted();coords=np.array([inv@Vector(v) for v in new],dtype=np.float32)
                o.data.vertices.foreach_set('co',coords.ravel());o.data.update()
                if n=='Iris diaphragm':
                    uv=o.data.uv_layers.get('D28_OPTICAL_UV')
                    if uv is None:raise ValueError('Missing native iris UV contract')
                    delta=np.column_stack(((new-old)@X/.032,(new-old)@Z/.032))
                    for loop,item in zip(o.data.loops,uv.data):item.uv+=Vector(delta[loop.vertex_index])
                o['D32 anterior window']='Contact-limited true optical transition. Native bore and baffle retained.'
        return {s:q['report'] for s,q in A.items()}
    finally:w.scene=prev
