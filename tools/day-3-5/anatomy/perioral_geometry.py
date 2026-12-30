"""Conforming perioral patch and editable screened depth fairing. Generic native replay; private plan supplies native old weights and offsets."""
import bpy,numpy as np,hashlib,collections,json
from mathutils.bvhtree import BVHTree
FACE='FaceFit and folded lid margins';KEY='D35 | Continuous perioral depth'

def native(o):
    e=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=e.to_mesh()
    try:
        m.calc_loop_triangles();P=np.array([tuple(e.matrix_world@v.co) for v in m.vertices]);T=np.array([tuple(t.vertices) for t in m.loop_triangles]);mat=np.array([m.polygons[t.polygon_index].material_index for t in m.loop_triangles]);assert len(m.polygons)==len(T);return P,T,mat
    finally:e.to_mesh_clear()

def fingerprint(p,T,mat):
    h=hashlib.sha256();h.update(p.astype('<f8').tobytes());h.update(T.astype('<i8').tobytes());h.update(mat.astype('<i8').tobytes());return h.hexdigest()

def tree(p,t):return BVHTree.FromPolygons(p.tolist(),t.tolist(),all_triangles=True)
def nonincident(X,T):
    a=[set(t) for t in T];return {(i,j)for i,j in X.overlap(X) if i<j and not a[i]&a[j]}
def geometry(P,T):
    x=P[T];n=np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]);a=np.linalg.norm(n,axis=1);return a,n/np.maximum(a[:,None],1e-30)
def attr_values(a):
    k={'FLOAT':'value','FLOAT_VECTOR':'vector','BYTE_COLOR':'color','FLOAT_COLOR':'color','INT':'value','BOOLEAN':'value','FLOAT2':'vector'}[a.data_type];return k,np.array([getattr(d,k)if k=='value'else tuple(getattr(d,k))for d in a.data])
def edges(T):
    e=collections.defaultdict(list)
    for i,t in enumerate(T):
        for a,b in zip(t,np.roll(t,-1)):e[tuple(sorted((int(a),int(b))))].append(i)
    return e

def apply_perioral(scene,prefix,plan,variant='P0'):
    if variant not in ('P0','P1') or not scene.name.startswith('21 |'):raise ValueError('Isolated S21 and P0/P1 required')
    w=bpy.context.window;prev=w.scene;w.scene=scene;bpy.context.view_layer.update();o=scene.objects[prefix+' | '+FACE];old=o.data;new=None
    try:
        if set(o.users_scene)!={scene} or old.users!=1 or not old.shape_keys or KEY in old.shape_keys.key_blocks or o.modifiers or old.shape_keys.animation_data:raise ValueError('Shared, already edited, or animated face')
        P,T,mat=native(o);N=len(P);F=len(T);assert len(old.polygons)==F and len(old.vertices)==N and old.shape_keys.use_relative and not old.has_custom_normals and not old.uv_layers
        if fingerprint(P,T,mat)!=plan['native_fingerprint']:raise ValueError('Native plan fingerprint mismatch')
        TT=np.array(plan['new_triangles'],dtype=int);parents=np.array(plan['triangle_parent'],dtype=int);dy=np.array(plan['vertex_y_delta_m'],float);nv=len(dy);split=set(plan['split_original_triangles']);patch=set(plan['original_patch_triangles']);bd=set(plan['patch_boundary_vertex_ids']);lock=set(plan['locked_ids']);eye={v.index for v in old.vertices if any(k.weight>0 for k in v.groups)};assert len(eye)==504 and not eye&set(plan['old_patch_vertices'])
        assert len(TT)==len(parents) and np.all(parents[:F]==np.arange(F));unch=np.setdiff1d(np.arange(F),sorted(split));assert np.array_equal(TT[unch],T[unch]) and set(split)<=patch and set(plan['affected_old_vertex_ids'])==set(T[sorted(patch)].ravel())
        W=[]
        for i in range(N,nv):
            v=plan['new_vertex_weights'][str(i)];j=np.array([int(k)for k,a in v],int);f=np.array([float(a)for k,a in v]);assert j.min()>=0 and j.max()<N and np.all(f>=0) and abs(f.sum()-1)<1e-10;W.append((j,f))
        def interp(a):
            a=np.asarray(a);return np.concatenate([a,np.asarray([np.tensordot(f,a[j],axes=(0,0))for j,f in W])],axis=0)
        V=interp(P);Q=V.copy();Q[:,1]+=dy;changed=set(np.where(abs(dy)>1e-12)[0]);patchv=set(TT[np.isin(parents,list(patch))].ravel());assert changed<=patchv and not changed&(lock|bd|eye) and np.isfinite(dy).all() and max(abs(dy))<=.00221
        assert np.array_equal(V[:N],P) and np.array_equal(Q[:,[0,2]],V[:,[0,2]])
        # Every old triangle touched by depth or split is explicitly mapped,
        # including old unsplit faces incident to a moved old survivor.
        changed_old=set(int(i)for i,t in enumerate(T)if any(v in changed for v in t));affected_old=sorted(changed_old|split)
        attachments={}
        for x in scene.objects:
            if x.type!='CURVES' or not x.name.startswith(prefix+' | '):continue
            tr=x.data.attributes.get('d33_attach_triangle');own=x.data.attributes.get('d33_attach_owner');assert tr is not None
            ti=np.array([a.value for a in tr.data]);fi=np.ones(len(ti),bool)if own is None else np.array([a.value for a in own.data])==0;hit=np.isin(ti[fi],affected_old);attachments[x.name]=[int(fi.sum()),int(hit.sum())]
            if hit.any():raise ValueError('Affected face attachment '+x.name)
        newmat=mat[parents];a,n=geometry(P,T);b,u=geometry(V,TT);g,h=geometry(Q,TT);sums=np.bincount(parents,weights=b,minlength=F);normal0=np.sum(u*n[parents],axis=1);ar=g/b;dot=np.sum(u*h,axis=1);assert min(b)>1e-14 and min(g)>1e-14
        if max(abs(sums/a-1))>1e-5 or min(normal0)<.99999 or min(ar)<.50 or max(ar)>1.65 or min(dot)<.70:raise ValueError(('Triangle quality',float(max(abs(sums/a-1))),float(min(normal0)),float(min(ar)),float(max(ar)),float(min(dot))))
        ta,tb,tc=tree(P,T),tree(V,TT),tree(Q,TT);oldself=nonincident(ta,T);p0self=nonincident(tb,TT);p1self=nonincident(tc,TT)
        if oldself or p0self or p1self:raise ValueError(('Nonincident overlap',len(oldself),len(p0self),len(p1self)))
        contacts={}
        for x in scene.objects:
            if x==o or x.type!='MESH' or not x.name.startswith(prefix+' | '):continue
            p,t,_=native(x);C=tree(p,t);z,a0,a1=set(ta.overlap(C)),set(tb.overlap(C)),set(tc.overlap(C))
            if z or a0 or a1:contacts[x.name]=[len(z),len(a0),len(a1),len(a0-z),len(z-a0),len(a1-z),len(z-a1)]
            if z!=a0 or z!=a1:raise ValueError('External contact difference '+x.name)
        # Native closure first-hit and patch first-hit grid. P0 must be
        # geometrically equivalent, P1 preserves XZ and material roles.
        def grid(ids,shape):
            X=P[np.array(sorted(ids)),:][:,[0,2]];mi=X.min(0);ma=X.max(0);hits=[0,0,0];miss=0;roles=collections.Counter();dy0=[];dy1=[]
            for xx in np.linspace(mi[0],ma[0],shape[0]):
                for zz in np.linspace(mi[1],ma[1],shape[1]):
                    out=[b.ray_cast((float(xx),-.25,float(zz)),(0,1,0),.5)for b in (ta,tb,tc)];hs=[q[0] for q in out]
                    for i,h in enumerate(hs):hits[i]+=h is not None
                    if any((hs[0] is None)!=(h is None)for h in hs[1:]):miss+=1
                    if all(h is not None for h in hs):
                        roles[(int(mat[out[0][2]]),int(newmat[out[1][2]]),int(newmat[out[2][2]]))]+=1;dy0.append(abs(hs[0].y-hs[1].y)*1000);dy1.append(abs(hs[0].y-hs[2].y)*1000)
            trans=sum(v for k,v in roles.items()if len(set(k))!=1)
            return {'grid_n':shape[0]*shape[1],'hit_counts':hits,'miss_changed':miss,'role_changes':trans,'roles':{str(k):v for k,v in roles.items()},'p0_depth_max_mm':max(dy0),'p1_depth_max_mm':max(dy1),'p1_depth_rms_mm':float(np.sqrt(np.mean(np.asarray(dy1)**2)))}
        closure=grid([i for i in plan['crease_ids'] if i<N],(101,33));broad=grid(plan['old_patch_vertices'],(121,101))
        if closure['miss_changed'] or broad['miss_changed'] or closure['role_changes']>2 or broad['role_changes']>3 or max(closure['p0_depth_max_mm'],broad['p0_depth_max_mm'])>.005 or broad['p1_depth_max_mm']>2.21:raise ValueError(('First-hit',closure,broad))
        # Boundary surface triangle normal change and central curve anchors.
        oldE=edges(T);newE=edges(TT);bd_delta=[]
        for e in plan['original_boundary_edges']:
            e=tuple(e);q=newE[e];assert len(q)==2
            bd_delta.extend(np.degrees(np.arccos(np.clip(np.sum(u[q]*h[q],axis=1),-1,1))).tolist())
        # Old outer boundary and first native tangent collar exact positions;
        # inside triangle normal shall not noticeably break their interface.
        if max(bd_delta,default=0.)>12.:raise ValueError(('Boundary tangent',max(bd_delta)))
        # Snapshot native raw storage/keys separately; inherited E24 raw != Basis.
        raw=np.array([tuple(v.co)for v in old.vertices]);raw_new=interp(raw);keydesc=[]
        for k in old.shape_keys.key_blocks:
            v=np.array([tuple(x.co)for x in k.data]);keydesc.append((k.name,interp(v),k.value,k.slider_min,k.slider_max,k.interpolation,k.relative_key.name,k.vertex_group,k.mute))
        groups=[(g.name,g.lock_weight,[(v.index,k.weight)for v in old.vertices for k in v.groups if k.group==g.index])for g in o.vertex_groups];active_group=o.vertex_groups.active_index;active_key=o.active_shape_key_index;slots=[(m.link,m.material)for m in o.material_slots];mats=list(old.materials);attrs={}
        for at in old.attributes:
            if at.name.startswith('.') or at.name in ('position','material_index','sharp_face','sharp_edge'):continue
            if at.domain!='POINT' or at.data_type not in ('FLOAT','FLOAT_VECTOR','FLOAT_COLOR','BYTE_COLOR','INT','BOOLEAN','FLOAT2'):raise ValueError('Unknown topology attr '+at.name)
            k,v=attr_values(at)
            if at.data_type in ('INT','BOOLEAN') and any(np.any(v[j]!=v[j[0]])for j,f in W):raise ValueError('Discrete interpolation '+at.name)
            attrs[at.name]=(at.data_type,k,v,interp(v))
        edge_order=plan.get('edge_order', [])
        if edge_order:
            ordered=[tuple(map(int,e)) for e in edge_order]
            assert all(len(e)==2 and e[0]!=e[1] for e in ordered)
            assert len(ordered)==len(edges(TT)) and {tuple(sorted(e)) for e in ordered}==set(edges(TT))
        else:
            ordered=[]
        new=bpy.data.meshes.new(old.name+' • perioral conforming patch');new.from_pydata(raw_new.tolist(),ordered,TT.tolist());new.update()
        if ordered:assert [tuple(e.vertices[:]) for e in new.edges]==ordered, 'Explicit edge ordering changed in Blender'
        for m in mats:new.materials.append(m)
        for i,p in enumerate(new.polygons):p.material_index=int(newmat[i]);p.use_smooth=old.polygons[int(parents[i])].use_smooth;p.select=old.polygons[int(parents[i])].select
        for i,v in enumerate(new.vertices):v.select=old.vertices[i].select if i<N else False
        em={tuple(sorted(e.vertices[:])):e for e in old.edges}
        for e in new.edges:
            src=em.get(tuple(sorted(e.vertices[:])));e.use_edge_sharp=src.use_edge_sharp if src else False;e.select=src.select if src else False
        for name,(typ,k,prior,full) in attrs.items():
            at=new.attributes.new(name=name,type=typ,domain='POINT')
            for item,v in zip(at.data,full):setattr(item,k,v.item() if np.ndim(v)==0 else tuple(v))
            _,got=attr_values(at)
            if not np.array_equal(got[:N],prior):raise ValueError('Old attribute changed '+name)
        if old.color_attributes.active_color:new.color_attributes.active_color=new.color_attributes[old.color_attributes.active_color.name]
        o.data=new
        for s,(link,m)in zip(o.material_slots,slots):s.link=link;s.material=m
        if len(o.vertex_groups)!=0:raise ValueError('Unexpected groups after replacement')
        for name,locked,gg in groups:
            g=o.vertex_groups.new(name=name);g.lock_weight=locked;by=collections.defaultdict(list)
            for i,we in gg:by[we].append(i)
            for we,idx in by.items():g.add(idx,we,'REPLACE')
        o.vertex_groups.active_index=active_group
        for name,Praw,val,sm,sx,intr,rel,vg,mute in keydesc:
            k=o.shape_key_add(name=name,from_mix=False);k.data.foreach_set('co',Praw.astype(np.float32).ravel());k.slider_min=sm;k.slider_max=sx;k.interpolation=intr;k.vertex_group=vg;k.mute=mute;k.value=val
        for name,_,_,_,_,_,rel,_,_ in keydesc:o.data.shape_keys.key_blocks[name].relative_key=o.data.shape_keys.key_blocks[rel]
        K=o.shape_key_add(name=KEY,from_mix=False);K.relative_key=o.data.shape_keys.key_blocks[0];inv=np.array(o.matrix_world.inverted().to_3x3());d=np.zeros_like(Q);d[:,1]=dy;K.data.foreach_set('co',(keydesc[0][1]+d@inv.T).astype(np.float32).ravel());K.slider_min=0.;K.slider_max=1.;K.value=0.
        o.data.vertices.foreach_set('co',raw_new.astype(np.float32).ravel());o.data.update();o.active_shape_key_index=active_key;bpy.context.view_layer.update()
        a0=native(o);K.value=1.;bpy.context.view_layer.update();a1=native(o)
        err0=float(np.max(np.linalg.norm(a0[0]-V,axis=1)));err1=float(np.max(np.linalg.norm(a1[0]-Q,axis=1)));oldraw=bool(np.array_equal(np.array([tuple(v.co)for v in o.data.vertices])[:N],raw));oldkeys=all(np.array_equal(np.array([tuple(v.co)for v in o.data.shape_keys.key_blocks[name].data])[:N],rawk[:N])for name,rawk,*_ in keydesc);oldgroups=groups==[(g.name,g.lock_weight,[(v.index,k.weight)for v in o.data.vertices for k in v.groups if k.group==g.index])for g in o.vertex_groups]
        protected=np.setdiff1d(np.arange(N),list(changed));assert oldraw and oldkeys and oldgroups and o.vertex_groups.active_index==active_group and o.active_shape_key_index==active_key and np.array_equal(a0[0][:N],P) and np.array_equal(a1[0][protected],P[protected]) and np.array_equal(a0[1],TT) and np.array_equal(a1[1],TT) and np.array_equal(a0[2],newmat) and np.array_equal(a1[2],newmat) and err0<1e-7 and err1<1e-7
        K.value=1. if variant=='P1' else 0.;bpy.context.view_layer.update()
        r={'variant':variant,'old_new_vertices':[N,nv],'old_new_triangles':[F,len(TT)],'old_raw_exact':oldraw,'old_keys_exact':oldkeys,'old_groups_exact':oldgroups,'old_attributes_exact':True,'old_eval_p0_exact':True,'protected_eval_p1_exact':True,'old_untouched_triangle_ids_exact':True,'native_replay_p0_um':err0*1e6,'native_replay_p1_um':err1*1e6,'old_changed_or_split_triangles':affected_old,'static_contacts':contacts,'nonincident_self_counts':[len(oldself),len(p0self),len(p1self)],'attachment_hits':attachments,'p0_parent_area_error':float(max(abs(sums/a-1))),'p0_parent_normal_dot_min':float(min(normal0)),'p1_area_ratio_minmax':[float(min(ar)),float(max(ar))],'p1_normal_dot_min':float(min(dot)),'outer_tangent_rotation_deg_max':max(bd_delta,default=0.),'closure_first_hit':closure,'patch_first_hit':broad,'plan_metrics':plan['metrics'],'witness_dihedral_deg':plan['witness_dihedral_deg']}
        if old.users==0:bpy.data.meshes.remove(old)
        return r
    except:
        if new is not None:
            if o.data==new:o.data=old
            if new.users==0:bpy.data.meshes.remove(new)
        raise
    finally:w.scene=prev

def set_perioral_variant(scene,prefix,variant):
    assert variant in ('P0','P1');w=bpy.context.window;prev=w.scene;w.scene=scene;scene.objects[prefix+' | '+FACE].data.shape_keys.key_blocks[KEY].value=1. if variant=='P1'else 0.;bpy.context.view_layer.update();w.scene=prev
