"""Guarded optional native static facial components. Only on isolated scene;
no new animation, geometry nodes, material or groom edits."""
from pathlib import Path
import sys,json,hashlib,itertools
import bpy,numpy as np
from mathutils import Vector
from perioral_reconstruction import F,edges,quality as ordinary_quality
from static_purse import quality as pose_quality
from infraorbital_pad import capsule_aabb
from static_purse import combined_aabb_clear

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def actual_capsule_aabbs(scene,prefix):
    # Read the current actual groom, including a separately promoted tier.
    # The source export is only a geometry/state fingerprint, not a
    # substitute for the actual combined consumer buffers.
    lo=[];hi=[]
    for layer in ('Scalp','Brows','Lashes'):
        ob=scene.objects[prefix+' | '+layer+' • strand groom']
        assert not ob.modifiers and np.array_equal(np.asarray(ob.matrix_world),np.eye(4))
        d=ob.data;ns=np.asarray([len(q.points)for q in d.curves],int);assert len(ns)>0 and np.all(ns==ns[0])
        P=np.empty((len(d.points),3),np.float32);R=np.empty(len(d.points),np.float32)
        d.attributes['position'].data.foreach_get('vector',P.ravel());d.attributes['radius'].data.foreach_get('value',R)
        P=P.reshape(len(ns),int(ns[0]),3).astype(float)*1000.;R=R.reshape(P.shape[:2]).astype(float)*1000.
        rad=np.maximum(R[:,:-1],R[:,1:])[...,None]+.0002
        lo.append((np.minimum(P[:,:-1],P[:,1:])-rad).reshape(-1,3));hi.append((np.maximum(P[:,:-1],P[:,1:])+rad).reshape(-1,3))
    return np.concatenate(lo),np.concatenate(hi)

def pose_rays(P,T,M,X,pair,affected,old=None,c=None):
    # Closed patch is a native material-2 strip, not a depth-based texture.
    # Rays are checked on common orthographic directions; the sealed strip
    # may project differently, but no ray through its actual banks can see
    # a missing carrier or a separate oral cavity.
    rows=[];lip=np.unique(T[M!=0]);strip=np.flatnonzero(M==2)
    for yaw,elev in c['oral_views_deg']:
        y,e=np.deg2rad([yaw,elev]);d=np.array([np.sin(y)*np.cos(e),np.cos(y)*np.cos(e),np.sin(e)]);U=np.array([np.cos(y),-np.sin(y),0.]);V=np.cross(U,d);V/=np.linalg.norm(V)
        z=P[lip];p0=np.c_[z@U,z@V];lo=p0.min(0);hi=p0.max(0)
        # Central strip and its native upper/lower rail witnesses.
        points=np.concatenate((P[pair].mean(1),P[pair[:,0]],P[pair[:,1]],P[T[strip]].mean(1)),axis=0)
        miss=0;by={}
        for q in points:
            h,_,i,_=X.ray_cast(Vector(q-d*.25),Vector(d),.5)
            if h is None:miss+=1
            else:
                by[int(M[i])]=by.get(int(M[i]),0)+1
                assert M[i] in (0,1,2) and np.dot(np.asarray(h)-q,d)<=c['witness_tol_m']
        assert not miss,('actual sealed rail witness open',yaw,elev,miss)
        # Dense grid orthogonal to view; recorded rather than requiring
        # static projected lip silhouette. At front/ordinary +/-35 the
        # centered mouth lies wholly inside facial skin: holes forbidden.
        hits=0;roles={};mask=[]
        for uu in np.linspace(lo[0],hi[0],c['oral_grid'][0]):
            for vv in np.linspace(lo[1],hi[1],c['oral_grid'][1]):
                origin=U*uu+V*vv-d*.25
                h,_,i,_=X.ray_cast(Vector(origin),Vector(d),.5)
                if h is None:mask.append(-1);continue
                hits+=1;roles[int(M[i])]=roles.get(int(M[i]),0)+1;mask.append(int(M[i]))
        if abs(yaw)<=35 and abs(elev)<=10:assert hits==len(mask),('ordinary mouth aperture',yaw,elev,hits,len(mask))
        if yaw==0 and elev==0:assert roles.get(2,0)>0,'front sealed material disappeared'
        rows.append({'view':[yaw,elev],'rail_witness_count':len(points),'rail_roles':by,'grid_hits':hits,'grid_total':len(mask),'grid_roles':roles})
    return rows

def protected_rays(R,Q,X,oldQ,oldX,affected,config):
    # Fixed old frontal oral and nose-tip origins; intentional changed
    # oral projected material roles are not mistaken for failures. Nose
    # and all previously untouched parents retain exact first-hit.
    p,t,m,_=oldQ;lp=p[np.unique(t[m!=0])];lo=lp.min(0);hi=lp.max(0);tx=p[config['witness_tip_id'],0]
    o=[(float(x),-.25,float(z))for x in np.linspace(lo[0],hi[0],81)for z in np.linspace(lo[2],hi[2],41)]
    cl=p[np.unique(t[m==2])];o.append((float((lo[0]+hi[0])/2),-.25,float(np.median(cl[:,2]))));o.extend((float(tx+dx),-.25,float(z))for dx in (-.003,0.,.003)for z in np.linspace(-.02,.02,41))
    moved=set(int(i)for i in affected);changed=0
    for j,origin in enumerate(o):
        h,_,i,_=oldX.ray_cast(origin,(0,1,0),.5);k,_,n,_=X.ray_cast(origin,(0,1,0),.5)
        assert (h is None)==(k is None),('new or lost oral/tip ray',j)
        if h is None:continue
        if j>=3322 or (i not in moved and n not in moved):
            assert i==n and Mrole(Q,n)==Mrole(oldQ,i) and abs(h.y-k.y)<config['witness_tol_m'],('protected first-hit drift',j,i,n,k.y-h.y)
        else:changed+=1
    return len(o),changed

def Mrole(Q,i):return int(Q[2][i])

def apply_component(scene,prefix,config,mode):
    c=config;sys.path.insert(0,str(Path(c['helper_path']).resolve()));sys.path.insert(0,str(Path(c['relief_path']).resolve()));import refine_native as R;from relief_refine import basal;from apply_relief import payload,same
    assert sha(c['native_path'])==c['native_sha256'] and sha(c['field_path'])==c['field_sha256']
    a=np.load(c['native_path']);f=np.load(c['field_path']);D=f['delta'];locked=f['locked'];affected=f['affected_parents'];assert not np.any(D[locked]) and np.isfinite(D).all()
    bpy.context.window.scene=scene;bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study'];bpy.context.view_layer.update();o=scene.objects[prefix+' | '+F]
    assert o.data.users==1 and set(o.users_scene)=={scene} and not o.modifiers and not o.data.has_custom_normals and np.array_equal(np.asarray(o.matrix_world),np.eye(4))
    P,T,M,N=R.native(o,True);assert all(np.array_equal(x,y) for x,y in zip((P,T,M),(a[F+'__P'],a[F+'__T'],a[F+'__M']))) and D.shape==P.shape
    used=np.any(D!=0,axis=1);assert np.array_equal(np.flatnonzero(used[T].any(1)),affected)
    for ob in scene.objects:
        if ob.type=='CURVES':
            ti=np.array([v.value for v in ob.data.attributes['d33_attach_triangle'].data]);assert not np.any(D[T[ti]])
    K=o.data.shape_keys.key_blocks;assert K.use_relative if hasattr(K,'use_relative') else o.data.shape_keys.use_relative
    assert not o.data.shape_keys.animation_data and c['new_key'] not in K
    coords={k.name:np.array([tuple(p.co)for p in k.data])for k in K};vals={k.name:float(k.value)for k in K if k.name!='Basis'};meta={k.name:(k.relative_key.name,k.slider_min,k.slider_max,k.interpolation,k.vertex_group,k.mute)for k in K};raw=np.array([tuple(v.co)for v in o.data.vertices]);pay=payload(o,R);active=o.active_shape_key_index;old_keys=list(K.keys())
    statecfg=json.load(open(c['states_path']));states=statecfg['states'];assert len(states)==33
    e=edges(T);ep=np.asarray([e[k]for k in sorted(e)if len(e[k])==2]);identity=np.arange(len(T));others={ob.name:R.native(ob,True)for ob in scene.objects if ob.type=='MESH'and ob!=o};refs={n:R.tree(q)for n,q in others.items()}
    def setstate(st):
        for n,v in vals.items():K[n].value=st.get(n,v)
        bpy.context.view_layer.update()
    def snap():
        Q=R.native(o,True);X=R.tree(Q);return Q,X,R.nonincident(X,T),{n:set(X.overlap(b))for n,b in refs.items()}
    base=[]
    for i,st in enumerate(states):
        setstate(st);Q,X,ss,cc=snap();assert np.array_equal(Q[0],a[F+'__state_'+str(i)+'__P']);assert not np.any(D[T[np.asarray(sorted({p for z in cc.values()for p,_ in z}),int)]])
        w=R.witnesses({F:Q},{F:X},c);b=basal(R,X,M,c);base.append((Q,X,ss,cc,w,b))
    setstate({});assert np.array_equal(R.native(o)[0],P)
    k=o.shape_key_add(name=c['new_key'],from_mix=False);k.relative_key=K['Basis'];k.slider_min=0.;k.slider_max=1.;k.data.foreach_set('co',(coords['Basis']+D).astype(np.float32).ravel())
    reports=[];selected=[]
    for i,st in enumerate(states):
        setstate(st);Z,Y,ss0,cc0,w0,b0=base[i]
        dose=(0.,.25,.5,.75,1.,0.) if mode=='A1' or i in set(f['pose_state_ids']) else (0.,)
        for v in dose:
            k.value=v;bpy.context.view_layer.update();Q,X,ss,cc=snap();assert np.array_equal(Q[1],T) and np.array_equal(Q[2],M);err=float(np.linalg.norm(Q[0]-Z[0]-D*v,axis=1).max());assert err<c['replay_tol_m'];assert np.array_equal(Q[0][~used],Z[0][~used]) and np.array_equal(Q[0][locked],Z[0][locked]);assert ss==ss0,('native self pair change',i,v,sorted(ss-ss0),sorted(ss0-ss));assert cc==cc0,('native external pair change',i,v,[(n,len(cc[n]-cc0[n]),len(cc0[n]-cc[n]))for n in cc if cc[n]!=cc0[n]])
            if v==0.:
                assert np.array_equal(Q[0],Z[0]) and np.array_equal(Q[3],Z[3])
                row={'state':i,'value':v,'replay_m':err,'rollback_exact':True}
            elif mode=='A1':
                w=R.witnesses({F:Q},{F:X},c);b=basal(R,X,M,c);R.witness_equal(w0,w,identity,c['witness_tol_m']);R.witness_equal(b0,b,identity,c['witness_tol_m']);q=ordinary_quality(Z[0]*1000,T,(Q[0]-Z[0])*1000,ep,c['quality']);assert q['pass'],('actual A1 quality',i,v,q)
                row={'state':i,'value':v,'replay_m':err,'quality':q,'oral_tip_rays':len(w),'basal_rays':len(b)}
            else:
                pair=f['pairs'];v0=Z[0][pair[:,0]]-Z[0][pair[:,1]];v1=Q[0][pair[:,0]]-Q[0][pair[:,1]];separation=float(np.linalg.norm(v1-v0,axis=1).max())*1000;assert separation<=c['pair_gap_delta_mm']
                len0=np.linalg.norm(v0,axis=1)*1000;len1=np.linalg.norm(v1,axis=1)*1000;assert np.all(len1[len0<=.10]<=.10+1e-5)
                assert np.linalg.norm(v1[len0<1e-8],axis=1).max(initial=0)<c['replay_tol_m']
                # The forward displacement uses the same pair station,
                # preserving vector more strictly than signed local gap.
                q=pose_quality(Z[0]*1000,T,(Q[0]-Z[0])*1000,ep,f['core'],c['quality']);assert q['pass'],('actual P1 quality',i,v,q)
                n,chg=protected_rays(R,Q,X,Z,Y,affected,c);b=basal(R,X,M,c)
                for j,(g,h) in enumerate(zip(b0,b)):
                    if g is None or h is None:assert g==h,('basal miss',i,v,j);continue
                    if g[2] not in set(affected) and h[2] not in set(affected):assert g[1]==h[1] and g[2]==h[2] and abs(g[0]-h[0])<c['witness_tol_m'],('protected basal',i,v,j,g,h)
                    elif g[2] not in set(affected) and Z[0][T[g[2]],2].mean()>=c['quality']['nasal_protect_z_mm']*.001:assert g[1]==h[1] and g[2]==h[2] and abs(g[0]-h[0])<c['witness_tol_m'],('nasal basal blocked',i,v,j,g,h)
                rr=pose_rays(Q[0],T,M,X,pair,affected,c=c)
                row={'state':i,'value':v,'replay_m':err,'paired_gap_vector_error_mm':separation,'quality':q,'fixed_front_witnesses':n,'changed_oral_witnesses':chg,'basal_rays':len(b),'closure_views':rr}
            reports.append(row)
            if v>0: selected.append(Q[0])
        print('ACTUAL_NATIVE_STATE',mode,i,len(reports),flush=True)
    # All nonzero-dose actual triangulated surfaces vs current native shafts.
    # Swept endpoint AABB of each sampled geometry is conservative.
    A=np.asarray(selected)*1000;lo,hi=actual_capsule_aabbs(scene,prefix);block,seg=combined_aabb_clear(A,T,affected,np.zeros_like(D),lo,hi);assert not block,('actual moved surface capsule AABB unresolved',block[:12])
    setstate({});k.value=0.;bpy.context.view_layer.update();o.active_shape_key_index=active;same(pay,payload(o,R));assert np.array_equal(np.asarray([tuple(v.co)for v in o.data.vertices]),raw);assert list(K.keys())[:-1]==old_keys
    for n,z in coords.items():
        h=K[n];assert np.array_equal(np.array([tuple(p.co)for p in h.data]),z) and (h.relative_key.name,h.slider_min,h.slider_max,h.interpolation,h.vertex_group,h.mute)==meta[n]
    for n,z in others.items():assert all(np.array_equal(x,y)for x,y in zip(z,R.native(scene.objects[n],True)))
    Q0=R.native(o,True);assert np.array_equal(Q0[0],P) and np.array_equal(Q0[3],N),('final exact neutral P/N',np.max(abs(Q0[0]-P)),np.max(abs(Q0[3]-N)))
    return {'decision':'PASS','mode':mode,'new_key':c['new_key'],'default':0.,'old_neutral_exact':True,'old_keys_raw_groups_attrs_exact':True,'all_other_meshes_exact':True,'old_state_count':len(states),'actual_evaluations':len(reports),'actual_nonzero_evaluations':len(selected),'capsule_aabb_candidates':seg,'all_actual_changed_faces_capsule_aabb_disjoint':True,'new_key_current_value':float(k.value),'reports':reports,'scope':'Static shape key, independent visual and ocular ray guard pending; P1 nonstacked with D36 and crown1.'}
def apply_under_eye(scene,prefix,config):return apply_component(scene,prefix,config,'A1')
def apply_static_purse(scene,prefix,config):return apply_component(scene,prefix,config,'P1')
