"""Reversible same-field facial contour study; no private registration or source parameters.
Runtime config defines native model bounds in metres; width<0 narrows, depth>0 moves posteriorly. Only selected combination certified."""
import bpy, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
FACE='FaceFit and folded lid margins'; SUPPORT='Cranial vault and cervical support'
KEYS=('D31 | Cheek-jaw width study','D31 | Cheek-jaw depth study')

def smoother(x):
    x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))
def ramp(x,a,b):
    if not b>a:raise ValueError('Invalid field bounds')
    return smoother((x-a)/(b-a))
def native(o):
    e=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=e.to_mesh()
    try:
        m.calc_loop_triangles()
        P=np.array([e.matrix_world@p.co for p in m.vertices],float)
        F=np.array([tuple(t.vertices) for t in m.loop_triangles],int)
        N=np.zeros_like(P);M=e.matrix_world.to_3x3().inverted_safe().transposed()
        for l,n in zip(m.loops,m.corner_normals):N[l.vertex_index]+=np.array(M@n.vector)
        N/=np.maximum(np.linalg.norm(N,axis=1)[:,None],1e-30)
        return P,F,N
    finally:e.to_mesh_clear()
def base(o):
    b=o.data.shape_keys.key_blocks[0].data if o.data.shape_keys else o.data.vertices
    return np.array([o.matrix_world@p.co for p in b],float)
def tree(p,f):return BVHTree.FromPolygons(p,f,all_triangles=True)
def roots(scene,prefix):
    return np.array([o.matrix_world@o.data.points[c.first_point_index].position for o in scene.objects if o.name.startswith(prefix+' | ') and o.type=='CURVES' for c in o.data.curves],float).reshape(-1,3)
def field(p,c,kd):
    z,y=p[:,2],p[:,1];x=p[:,0]-c['center_x_m']
    a,b,d,e=c['z_band_m'];w=ramp(z,a,b)*(1-ramp(z,d,e))
    a,b=c['y_band_m'];w*=1-ramp(y,a,b)
    a,b=c['core_transition_z_m'];lo,hi=c['core_radii_m']
    core=lo+(hi-lo)*ramp(z,a,b)
    w*=smoother((abs(x)-core)/c['core_feather_m'])
    if kd:
        ds=np.array([min(kd.find(Vector(q))[2],kd.find(Vector((2*c['center_x_m']-q[0],q[1],q[2])))[2]) for q in p]);a,b=c['guard_distance_m']
        w*=ramp(ds,a,b)
    U=np.zeros_like(p);V=np.zeros_like(p)
    U[:,0]=w*x/c['x_scale_m'];V[:,1]=w
    return U,V
def prepare(scene,prefix,config):
    if bpy.context.window.scene!=scene:raise ValueError('Select requested scene before prepare')
    os=[scene.objects[prefix+' | '+n] for n in (FACE,SUPPORT)]
    M=[native(o) for o in os]; B=[base(o) for o in os]
    stat=[native(o) for o in scene.objects if o.type=='MESH' and o not in os and o.name.startswith(prefix+' | ')]
    BT=[tree(*m[:2]) for m in M];ST=[tree(*m[:2]) for m in stat]
    guard=list(roots(scene,prefix));contacts=[]
    for k,(p,f,n) in enumerate(M):
        sets=[set(BT[k].overlap(t)) for t in ST];contacts.append(sets)
        for hits in sets:
            for i,j in hits:guard.extend(p[f[i]])
    kd=None
    if guard:
        kd=KDTree(len(guard))
        for i,p in enumerate(guard):kd.insert(Vector(p),i)
        kd.balance()
    G=[list(field(p,config,kd)) for p in B]
    group=os[1].vertex_groups.get('FaceRim_36_original_indices')
    if group is None:raise ValueError('Missing native interface group')
    si=[v.index for v in os[1].data.vertices if any(g.group==group.index and g.weight>0 for g in v.groups)]
    dd=np.linalg.norm(B[1][si,None]-B[0][None,:],axis=2);fi=dd.argmin(1)
    if len(set(fi))!=len(si) or dd.min(1).max()>config['seam_tol_m']:raise ValueError('Unexpected native seam')
    seam=(B[1][si]+B[0][fi])*.5;g=field(seam,config,kd)
    for j in range(2):
        G[0][j][fi]=g[j];G[1][j][si]=g[j]
    return dict(objects=os,native=M,basis=B,field=G,trees=BT,static=ST,contacts=contacts,seam=(np.asarray(fi),np.asarray(si)),roots=roots(scene,prefix))
def edge_angles(p,f,q,g,fi,si):
    a={int(i):int(j) for i,j in zip(fi,si)}
    def entries(F,ids):
        z={}
        for k,t in enumerate(F):
            for i,j in zip(t,np.roll(t,-1)):
                if i in ids and j in ids:z[tuple(sorted((int(i),int(j))))]=k
        return z
    E=entries(f,set(fi));H=entries(g,set(si))
    def normal(v,t):
        u=np.cross(v[t[1]]-v[t[0]],v[t[2]]-v[t[0]])
        return u/max(np.linalg.norm(u,axis=-1),1e-30)
    vals=[]
    for (i,j),k in sorted(E.items()):
        h=H.get(tuple(sorted((a[i],a[j]))))
        if h is not None:vals.append(np.degrees(np.arccos(np.clip(normal(p,f[k])@normal(q,g[h]),-1,1))))
    return np.array(vals)
def validate(plan,width_m,depth_m,config):
    M=plan['native'];F=[m[1] for m in M];P=[m[0] for m in M];G=plan['field'];B=plan['basis'];T=plan['trees'];fi,si=plan['seam']
    D=[width_m*g[0]+depth_m*g[1] for g in G];Q=[p+d for p,d in zip(P,D)]
    if max(np.linalg.norm(d,axis=1).max() for d in D)>config['key_span_m']*1.5:raise ValueError('Excess displacement')
    out={'width_m':width_m,'depth_m':depth_m,'parts':[],'errors':[]}
    U=[tree(q,f) for q,f in zip(Q,F)]
    for k,(p,q,f,d) in enumerate(zip(P,Q,F,D)):
        active=np.linalg.norm(d,axis=1)>1e-12
        if np.any(np.linalg.norm(B[k]-p,axis=1)[active]>1e-7):out['errors'].append('Active existing shape key overlap')
        def tri_normal(x):a=x[f];return np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
        a,b=tri_normal(p),tri_normal(q);am,bm=np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1);moved=active[f].any(1);nz=moved&(am>1e-12)
        area=float(np.min(bm[nz]/am[nz])) if nz.any() else 1.
        normal=float(np.min(np.sum(a[nz]*b[nz],axis=1)/np.maximum(am[nz]*bm[nz],1e-30))) if nz.any() else 1.
        adj=[set(t) for t in f]
        def self_hits(t):return {(i,j) for i,j in t.overlap(t) if i<j and not adj[i]&adj[j]}
        added=self_hits(U[k])-self_hits(T[k]);pair_add=0;pair_remove=0;contact_move=0.
        for t,old in zip(plan['static'],plan['contacts'][k]):
            cur=set(U[k].overlap(t));pair_add+=len(cur-old);pair_remove+=len(old-cur)
            if old:
                ids=np.unique(f[[i for i,j in old]].ravel())
                contact_move=max(contact_move,float(np.linalg.norm(d[ids],axis=1).max()))
        out['parts'].append(dict(changed=int(active.sum()),max_mm=float(np.linalg.norm(d,axis=1).max()*1000),min_area_ratio=area,min_normal_dot=normal,new_nonincident=len(added),new_static_pairs=pair_add,lost_static_pairs=pair_remove,max_static_contact_delta_mm=contact_move*1000))
        if area<config['min_area_ratio'] or normal<=0 or added or pair_add or pair_remove or contact_move>1e-10:out['errors'].append('Mechanical component '+str(k))
    smap={int(i):int(j) for i,j in zip(fi,si)}
    a=set(T[0].overlap(T[1]));b=set(U[0].overlap(U[1]))
    nonlocal_new=[(i,j) for i,j in b-a if not ({smap[k] for k in F[0][i] if k in smap}&set(F[1][j]))]
    seam_err=np.linalg.norm((Q[0][fi]-Q[1][si])-(P[0][fi]-P[1][si]),axis=1).max()
    old_ang=edge_angles(P[0],F[0],P[1],F[1],fi,si);new_ang=edge_angles(Q[0],F[0],Q[1],F[1],fi,si)
    growth=float(np.max(new_ang-old_ang)) if len(old_ang) else 0.
    out.update(new_cross_nonseam=len(nonlocal_new),seam_delta_error_um=float(seam_err*1e6),seam_edge_angle_before_deg=old_ang.tolist(),seam_edge_angle_after_deg=new_ang.tolist(),max_seam_angle_growth_deg=growth)
    if nonlocal_new or seam_err>config['seam_tol_m'] or growth>config['max_seam_normal_growth_deg']:out['errors'].append('Shared surface interface')
    ds=[]
    for r in plan['roots']:
        x=Vector(r);ds.append(min(t.find_nearest(x)[3] for t in U)-min(t.find_nearest(x)[3] for t in T))
    max_root=float(max(map(abs,ds),default=0.));out['max_root_distance_delta_mm']=max_root*1000
    if max_root>config['root_tol_m']:out['errors'].append('Groom roots moved relative to skin')
    return Q,out
def apply_facial_contour(scene,prefix='D31',width_m=0.,depth_m=0.,config=None):
    if config is None or not scene.name.startswith('17 |'):raise ValueError('Isolated Scene17 and explicit native config required')
    span=config['key_span_m']
    if span<=0 or max(abs(width_m),abs(depth_m))>span:raise ValueError('Out of bounded key range')
    win=bpy.context.window;prev=win.scene;win.scene=scene;bpy.context.view_layer.update()
    made=[]
    try:
        plan=prepare(scene,prefix,config);Q,report=validate(plan,width_m,depth_m,config)
        if report['errors']:raise ValueError(report)
        for o,G in zip(plan['objects'],plan['field']):
            if set(o.users_scene)!={scene} or o.data.users!=1 or (o.data.shape_keys and any(k in o.data.shape_keys.key_blocks for k in KEYS)):raise ValueError('Shared/already modified anatomy')
        for o,G in zip(plan['objects'],plan['field']):
            if not o.data.shape_keys:made.append((o,o.shape_key_add(name='Basis',from_mix=False)))
            key=o.data.shape_keys.key_blocks[0]
            P=np.array([v.co[:] for v in key.data],float);inv=np.array(o.matrix_world.inverted().to_3x3(),float)
            for name,U,val in zip(KEYS,G,(width_m,depth_m)):
                k=o.shape_key_add(name=name,from_mix=False);made.append((o,k));k.relative_key=key
                k.data.foreach_set('co',(P+span*(U@inv.T)).astype(np.float32).ravel())
                k.slider_min=-1.;k.slider_max=1.;k.value=val/span
        bpy.context.view_layer.update()
        actual=[native(o) for o in plan['objects']]
        err=max(float(np.linalg.norm(m[0]-q,axis=1).max()) for m,q in zip(actual,Q))
        fi,si=plan['seam'];M=plan['native']
        def angle(A,B):return np.degrees(np.arccos(np.clip(np.sum(A*B,axis=1),-1,1)))
        growth=float(np.max(angle(actual[0][2][fi],actual[1][2][si])-angle(M[0][2][fi],M[1][2][si])))
        report.update(native_key_error_um=err*1e6,max_corner_normal_growth_deg=growth)
        if err>1e-7 or growth>config['max_seam_normal_growth_deg']:raise ValueError(report)
        return report
    except:
        for o,k in reversed(made):o.shape_key_remove(k)
        raise
    finally:win.scene=prev
