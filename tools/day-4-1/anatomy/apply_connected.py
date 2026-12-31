"""Apply one model-native, transferable, shared face/support shape field.

Runtime deformation data are explicit private inputs, never encoded here.
All old historical scene/object data are preserved. The support key is a
static dependent of the face slider so the shared seam cannot drift through
independent adjustment. No animation or rig is authored.
"""
from __future__ import annotations
import bpy,numpy as np,hashlib,json,collections,itertools
from pathlib import Path
from mathutils.bvhtree import BVHTree

FACE='FaceFit and folded lid margins'
SUPPORT='Cranial vault and cervical support'
KEY='D41 | Shared multiview width study'
NKEY='D36 | Neutral tissue continuity'
PKEY='D36 | Gentle purse • static pose'
def hashfile(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def native(o):
    e=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=e.to_mesh()
    try:
        m.calc_loop_triangles();return np.array([tuple(e.matrix_world@v.co)for v in m.vertices]),np.array([tuple(t.vertices)for t in m.loop_triangles]),np.array([m.polygons[t.polygon_index].material_index for t in m.loop_triangles])
    finally:e.to_mesh_clear()
def fingerprint(P,T,M):
    h=hashlib.sha256()
    for a,d in ((P,'<f8'),(T,'<i8'),(M,'<i8')):h.update(a.astype(d).tobytes())
    return h.hexdigest()
def tree(P,T):return BVHTree.FromPolygons(P.tolist(),T.tolist(),all_triangles=True)
def geom(P,T):
    V=P[T];N=np.cross(V[:,1]-V[:,0],V[:,2]-V[:,0]);A=np.linalg.norm(N,axis=1)
    return A,N/np.maximum(A[:,None],1e-30)
def nonincident(X,T):
    v=[set(t)for t in T];return {(i,j)for i,j in X.overlap(X)if i<j and not v[i]&v[j]}
def edges(T):
    e=collections.defaultdict(list)
    for i,t in enumerate(T):
        for a,b in zip(t,np.roll(t,-1)):e[tuple(sorted((int(a),int(b))))].append(i)
    return e
def angles(N,rows):
    return np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',N[rows[:,0]],N[rows[:,1]]),-1,1)))
def snapshot(o):
    K=o.data.shape_keys.key_blocks
    return dict(raw=np.array([tuple(v.co)for v in o.data.vertices]),key={x.name:(np.array([tuple(v.co)for v in x.data]),float(x.value),x.relative_key.name,x.vertex_group)for x in K},active=int(o.active_shape_key_index),
        edges=np.array([tuple(x.vertices)for x in o.data.edges]),corners=np.array([(l.vertex_index,l.edge_index)for l in o.data.loops]),groups={g.name:sorted((v.index,float(q.weight))for v in o.data.vertices for q in v.groups if q.group==g.index)for g in o.vertex_groups},uv={u.name:np.array([tuple(v.uv)for v in u.data])for u in o.data.uv_layers})
def verify_static(o,old):
    v=snapshot(o);assert np.array_equal(v['raw'],old['raw'])and np.array_equal(v['edges'],old['edges'])and np.array_equal(v['corners'],old['corners'])and v['groups']==old['groups']and v['uv'].keys()==old['uv'].keys()
    assert all(np.array_equal(v['uv'][n],a)for n,a in old['uv'].items())
    assert set(v['key'])>=set(old['key'])
    for n,(arr,val,rel,vg)in old['key'].items():
        aa,vv,rr,gg=v['key'][n];assert np.array_equal(arr,aa)and val==vv and rel==rr and vg==gg

def apply_connected(scene,prefix,config,selected=1.):
    c=config;assert scene.name.startswith('28 |');w=bpy.context.window;old_scene=w.scene;w.scene=scene;bpy.context.view_layer.update()
    f=scene.objects[prefix+' | '+FACE];s=scene.objects[prefix+' | '+SUPPORT];made=[];driver=None;pk=None;nk=None
    try:
        for o in (f,s):assert set(o.users_scene)=={scene} and o.data.users==1 and o.data.shape_keys and KEY not in o.data.shape_keys.key_blocks and not o.modifiers
        assert hashfile(c['field_path'])==c['field_sha256'] and hashfile(c['fit_report_path'])==c['fit_report_sha256'] and hashfile(c['native_contract_path'])==c['native_contract_sha256']
        data=np.load(c['field_path']);contract=np.load(c['native_contract_path']);report=json.loads(Path(c['fit_report_path']).read_text())
        P,T,M=native(f);S,ST,SM=native(s);assert fingerprint(P,T,M)==c['face_fingerprint'] and fingerprint(S,ST,SM)==c['support_fingerprint']
        D=np.asarray(data['face_delta'],float);DS=np.asarray(data['support_delta'],float);assert D.shape==P.shape and DS.shape==S.shape and np.all(np.isfinite(D))and np.all(np.isfinite(DS));assert not np.any(D[:,1:])and not np.any(DS[:,1:])
        seam=np.asarray(report['basis']['seam_pairs'],int);locked=np.asarray(report['basis']['face_locked'],int);slocked=np.asarray(report['basis']['support_locked'],int);assert np.array_equal(seam,contract['seam_pairs']);assert np.array_equal(D[seam[:,0]],DS[seam[:,1]])and not np.any(D[locked])and not np.any(DS[slocked])
        active=np.linalg.norm(D,axis=1)>1e-12;sactive=np.linalg.norm(DS,axis=1)>1e-12;fa=active[T].any(1);sa=sactive[ST].any(1)
        assert active.sum()==c['expected_face_vertices']and sactive.sum()==c['expected_support_vertices']and fa.sum()==c['expected_face_triangles']and sa.sum()==c['expected_support_triangles'];assert np.all(M[fa]==0)
        assert float(np.max(np.linalg.norm(D,axis=1))*1000.)<=c['max_face_delta_mm'] and float(np.max(np.linalg.norm(DS,axis=1))*1000.)<=c['max_support_delta_mm']
        # Actual root ownership from current scene, not old transcribed IDs.
        fh=set();sh=set();groom={}
        for o in scene.objects:
            if o.type!='CURVES' or not o.name.startswith(prefix+' | '):continue
            a=o.data.attributes;ti=np.array([v.value for v in a['d33_attach_triangle'].data]);ow=a.get('d33_attach_owner');isf=np.ones(len(ti),bool)if ow is None else np.array([v.value for v in ow.data])==0;fh.update(ti[isf].tolist());sh.update(ti[~isf].tolist());assert not np.any(fa[ti[isf]])and not np.any(sa[ti[~isf]]);groom[o.name]=dict(face_roots=int(isf.sum()),support_roots=int((~isf).sum()))
        assert np.array_equal(np.asarray(sorted(fh)),contract['hosts']) and np.array_equal(np.asarray(sorted(sh)),contract['support_hosts'])
        assert not np.any(D[contract['e24']])and not np.any(D[contract['lip']])and not np.any(D[contract['contactverts']]) and not np.any(DS[contract['support_lock']])
        oldf=snapshot(f);olds=snapshot(s);FK=f.data.shape_keys.key_blocks;SK=s.data.shape_keys.key_blocks;pk=FK[PKEY];nk=FK[NKEY];assert nk.value==1. and pk.value==0.
        refs={};other={}
        for o in scene.objects:
            if o not in (f,s) and o.type=='MESH' and o.name.startswith(prefix+' | '):
                a,t,m=native(o);refs[o.name]=tree(a,t);other[o.name]=fingerprint(a,t,m)
        lip=P[np.unique(T[M!=0])];lo=lip.min(0);hi=lip.max(0);cl=P[np.unique(T[M==2])];cx=float((lo[0]+hi[0])*.5);cz=float(np.median(cl[:,2]))
        tipx=P[c['nose_tip_vertex'],0];tip_samples=[(float(tipx+dx*.001),-.25,float(z*.001))for dx in c['tip_x_offsets_mm']for z in np.linspace(*c['tip_z_mm'])]
        def witness(X):
            roles=[]
            for x in np.linspace(lo[0],hi[0],81):
                for z in np.linspace(lo[2],hi[2],41):
                    h,_,i,_=X.ray_cast((float(x),-.25,float(z)),(0,1,0),.5);roles.append(-1 if h is None else int(M[i]))
            h,_,i,_=X.ray_cast((cx,-.25,cz),(0,1,0),.5);assert h is not None and M[i]==2 and all(x>=0 for x in roles)
            tips=[]
            for orig in tip_samples:
                q,_,j,_=X.ray_cast(orig,(0,1,0),.5);tips.append(None if q is None else (float(q.y),int(j)))
            return roles,(float(h.y),int(M[i])),tips
        FE,SE=edges(T),edges(ST);fr=np.array([r for r in FE.values()if len(r)==2 and fa[r].any()]);sr=np.array([r for r in SE.values()if len(r)==2 and sa[r].any()])
        sm={int(i):int(j)for i,j in seam};seamfaces=[]
        for e,rr in FE.items():
            if len(rr)!=1 or any(i not in sm for i in e):continue
            q=tuple(sorted((sm[e[0]],sm[e[1]])));ss=SE.get(q,[])
            if len(ss)==1:seamfaces.append((rr[0],ss[0]))
        sf=np.asarray(seamfaces,int);assert len(sf)>0
        def state():
            A,U,V=native(f);B,R,Wm=native(s);assert np.array_equal(U,T)and np.array_equal(V,M)and np.array_equal(R,ST)and np.array_equal(Wm,SM)
            X=tree(A,T);Y=tree(B,ST);pairs={'face_support':set(X.overlap(Y))}
            pairs.update({'face:'+n:set(X.overlap(q))for n,q in refs.items()});pairs.update({'support:'+n:set(Y.overlap(q))for n,q in refs.items()})
            return A,B,nonincident(X,T),nonincident(Y,ST),pairs,witness(X),geom(A,T),geom(B,ST)
        base={}
        for n,p in itertools.product((0.,.5,1.),repeat=2):
            nk.value=n;pk.value=p;bpy.context.view_layer.update();base[n,p]=state()
        nk.value=1.;pk.value=0.;bpy.context.view_layer.update();assert np.array_equal(native(f)[0],P)and np.array_equal(native(s)[0],S)
        # Static coupled slider; simple native single-property driver (no script,
        # external dependencies, skeleton or animation action).
        kf=f.shape_key_add(name=KEY,from_mix=False);made.append((f,kf));ks=s.shape_key_add(name=KEY,from_mix=False);made.append((s,ks))
        for o,k,d0,B0 in ((f,kf,D,FK[0]),(s,ks,DS,SK[0])):
            k.relative_key=B0;inv=np.asarray(o.matrix_world.inverted().to_3x3());b0=np.array([tuple(v.co)for v in B0.data]);k.data.foreach_set('co',(b0+d0@inv.T).astype(np.float32).ravel());k.slider_min=0.;k.slider_max=1.;k.value=0.
        fc=ks.driver_add('value');driver=fc.driver;driver.type='AVERAGE';var=driver.variables.new();var.name='coupled_face';var.type='SINGLE_PROP';tr=var.targets[0];tr.id_type='KEY';tr.id=f.data.shape_keys;tr.data_path=kf.path_from_id('value')
        results=[]
        for n,p in itertools.product((0.,.5,1.),repeat=2):
            nk.value=n;pk.value=p
            A0,B0,sf0,ss0,pairs0,w0,(af,nf),(as_,ns)=base[n,p]
            for val in (0.,.5,1.,0.):
                kf.value=val;bpy.context.view_layer.update();A,B,sf1,ss1,pairs1,w1,(a1,n1),(b1,m1)=state()
                assert abs(float(ks.value)-val)<1e-8
                err=max(float(np.max(np.linalg.norm(A-A0-val*D,axis=1))),float(np.max(np.linalg.norm(B-B0-val*DS,axis=1))))
                assert err<1e-7 and np.array_equal(A[locked],A0[locked])and np.array_equal(B[slocked],B0[slocked])and np.array_equal(A[:,1:],A0[:,1:])and np.array_equal(B[:,1:],B0[:,1:])
                if val==0.:assert np.array_equal(A,A0)and np.array_equal(B,B0)
                assert sf1==sf0 and ss1==ss0,('self overlap drift',n,p,val)
                assert pairs1==pairs0,('contact pair drift',n,p,val,[(k,sorted(pairs1[k]-v)[:12],sorted(v-pairs1[k])[:12])for k,v in pairs0.items()if pairs1[k]!=v])
                assert w1==w0,('protected closure/tip firsthit drift',n,p,val)
                ar=a1/af;br=b1/as_;fd=np.einsum('ij,ij->i',nf,n1);sd=np.einsum('ij,ij->i',ns,m1)
                assert min(ar[fa])>=c['area_min']and max(ar[fa])<=c['area_max']and min(br[sa])>=c['area_min']and max(br[sa])<=c['area_max']and min(fd[fa])>=c['normal_dot_min']and min(sd[sa])>=c['normal_dot_min'],('geometry strain',n,p,val,float(min(ar[fa])),float(max(ar[fa])),float(min(fd[fa])))
                angf0,angf1=angles(nf,fr),angles(n1,fr);angs0,angs1=angles(ns,sr),angles(m1,sr);growth=max(float(max(angf1-angf0)),float(max(angs1-angs0)));assert growth<c['max_dihedral_growth_deg'] and not np.any((angf1>90)&(angf0<=90))and not np.any((angs1>90)&(angs0<=90))
                seam0=A0[seam[:,0]]-B0[seam[:,1]];seam1=A[seam[:,0]]-B[seam[:,1]];sgap=float(np.max(np.linalg.norm(seam1,axis=1)));serr=float(np.max(np.linalg.norm(seam1-seam0,axis=1)));assert sgap<1e-7 and serr<1e-7
                sna0=np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',nf[sf[:,0]],ns[sf[:,1]]),-1,1)));sna1=np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',n1[sf[:,0]],m1[sf[:,1]]),-1,1)));seamgrowth=float(max(sna1-sna0));assert seamgrowth<c['max_seam_angle_growth_deg'],('seam tangent drift',n,p,val,seamgrowth)
                results.append(dict(N1=n,purse=p,new=val,support_value=float(ks.value),replay_nm=err*1e9,face_area_minmax=[float(min(ar[fa])),float(max(ar[fa]))],support_area_minmax=[float(min(br[sa])),float(max(br[sa]))],normal_dot_min=min(float(min(fd[fa])),float(min(sd[sa]))),max_dihedral_growth_deg=growth,seam_angle_p95_old_new=[float(np.percentile(sna0,95)),float(np.percentile(sna1,95))],max_seam_angle_growth_deg=seamgrowth,max_seam_gap_mm=sgap*1000,max_seam_gap_change_mm=serr*1000,contacts={n:len(q)for n,q in pairs1.items()if q},self=[len(sf1),len(ss1)],closure_tip_exact=True))
        nk.value=1.;pk.value=0.;kf.value=0.;bpy.context.view_layer.update();assert np.array_equal(native(f)[0],P)and np.array_equal(native(s)[0],S)
        verify_static(f,oldf);verify_static(s,olds)
        for o in scene.objects:
            if o.name in other:assert fingerprint(*native(o))==other[o.name]
        f.active_shape_key_index=oldf['active'];s.active_shape_key_index=olds['active'];kf.value=float(selected);bpy.context.view_layer.update();assert abs(float(ks.value)-float(selected))<1e-8
        return dict(key=KEY,selected=float(selected),support_driver='native single property; static coupled only',old_raw_keys_topology_uv_groups_exact=True,all_other_meshes_exact=True,face_moved_ids=np.flatnonzero(active).tolist(),support_moved_ids=np.flatnonzero(sactive).tolist(),face_affected_triangles=np.flatnonzero(fa).tolist(),support_affected_triangles=np.flatnonzero(sa).tolist(),face_locked=locked.tolist(),support_locked=slocked.tolist(),seam_pairs=seam.tolist(),groom=groom,host_rows_and_coords_exact=True,states=results,field_sha256=c['field_sha256'],fit_report_sha256=c['fit_report_sha256'])
    except:
        if nk is not None:nk.value=1.
        if pk is not None:pk.value=0.
        if driver is not None:
            try:ks.driver_remove('value')
            except Exception:pass
        for o,k in reversed(made):o.shape_key_remove(k)
        bpy.context.view_layer.update();raise
    finally:w.scene=old_scene
