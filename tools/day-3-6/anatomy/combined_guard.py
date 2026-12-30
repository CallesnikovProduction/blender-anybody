"""Verify actual combined reversible keys on isolated scene without changing any saved defaults."""
import bpy,numpy as np,collections
from purse_geometry import purse_plan,native,tree,geometry,nonincident,FACE,KEY as PKEY
from neutral_depth_geometry import KEY as NKEY

def verify_combined(scene,prefix,config,plan):
    w=bpy.context.window;prev=w.scene;w.scene=scene;bpy.context.view_layer.update()
    o=scene.objects[prefix+' | '+FACE];nk=o.data.shape_keys.key_blocks[NKEY];pk=o.data.shape_keys.key_blocks[PKEY]
    assert nk.value==1 and pk.value==0
    try:
        PN,T,M=native(o);nk.value=0.;bpy.context.view_layer.update();P,U,MM=native(o);assert np.array_equal(T,U) and np.array_equal(M,MM)
        dp,pr=purse_plan(P,T,M,config);dn=np.zeros_like(P);dn[:,1]=plan['delta_world_y_m'];assert np.max(np.linalg.norm(PN-(P+dn),axis=1))<1e-7
        nk.value=1.;pk.value=0.;bpy.context.view_layer.update();PN0,_,_=native(o);assert np.array_equal(PN0,PN)
        A0,G0=geometry(P,T);A1,G1=geometry(PN,T);act=np.any(np.isin(T,np.where(np.linalg.norm(PN-P+dp,axis=1)>1e-12)[0]),axis=1);purse_active=np.linalg.norm(dp,axis=1)>1e-12
        eye={v.index for v in o.data.vertices if any(g.weight>0 for g in v.groups)};assert not np.any(dp[list(eye)]) and np.array_equal(PN[list(eye)],P[list(eye)])
        t0=tree(PN,T);self0=nonincident(t0,T);refs={}
        for x in scene.objects:
            if x!=o and x.type=='MESH' and x.name.startswith(prefix+' | '):
                p,t,_=native(x);C=tree(p,t);refs[x.name]=(C,set(t0.overlap(C)))
        attach={}
        for x in scene.objects:
            if x.type!='CURVES' or not x.name.startswith(prefix+' | '):continue
            ti=np.array([v.value for v in x.data.attributes['d33_attach_triangle'].data]);ow=x.data.attributes.get('d33_attach_owner');fi=np.ones(len(ti),bool)if ow is None else np.array([a.value for a in ow.data])==0;hit=int(np.count_nonzero(act[ti[fi]]));assert not hit;attach[x.name]=[int(fi.sum()),hit]
        lip=P[pr['lip_vertex_ids']];lo=lip.min(0);hi=lip.max(0);tipx=P[plan['config']['nose_anchor_ids'][1],0];samples=[(float(tipx+dx),float(z))for dx in (-.003,0.,.003)for z in np.linspace(-.013,.009,41)]
        def profile(A):
            ans=[]
            for x,z in samples:
                h,_,i,_=A.ray_cast((x,-.25,z),(0,1,0),.5);ans.append(None if h is None else (float(h.y),int(M[i])))
            return ans
        profil0=profile(t0);states=[]
        for val in (0.,.25,.5,.75,1.,0.):
            pk.value=val;bpy.context.view_layer.update();Q,TT,MM=native(o);assert np.array_equal(TT,T) and np.array_equal(MM,M) and np.array_equal(Q[~purse_active],PN[~purse_active]);err=float(np.max(np.linalg.norm(Q-(PN+val*dp),axis=1)));assert err<1e-7
            if val==0.:assert np.array_equal(Q,PN)
            B,H=geometry(Q,T);a0=B[act]/A0[act];a1=B[act]/A1[act];d0=np.sum(G0[act]*H[act],axis=1);d1=np.sum(G1[act]*H[act],axis=1);assert min(a0)>.55 and max(a0)<1.6 and min(d0)>.9 and min(a1)>.55 and max(a1)<1.6 and min(d1)>.9
            A=tree(Q,T);self_=nonincident(A,T);assert not self_-self0;con={}
            for name,(other,old)in refs.items():
                new=set(A.overlap(other));assert new==old
                if old or new:con[name]=[len(old),len(new)]
            hits=0;roles=collections.Counter()
            for xx in np.linspace(lo[0],hi[0],81):
                for zz in np.linspace(lo[2],hi[2],41):
                    h,_,i,_=A.ray_cast((float(xx),-.25,float(zz)),(0,1,0),.5)
                    if h is not None:hits+=1;roles[int(M[i])]+=1
            h,_,i,_=A.ray_cast((pr['center_x_mm']/1000,-.25,pr['center_z_mm']/1000),(0,1,0),.5);assert hits==3321 and h is not None and M[i]==2 and roles[2]>0
            tip=profile(A);assert tip==profil0
            states.append({'N1':1.,'purse':val,'replay_um':err*1e6,'area_vs_S20':[float(min(a0)),float(max(a0))],'normal_dot_vs_S20':float(min(d0)),'area_vs_N1':[float(min(a1)),float(max(a1))],'normal_dot_vs_N1':float(min(d1)),'self_count':len(self_),'contact_pairs':con,'closure_face_hits':hits,'closure_roles':dict(roles),'center_role':int(M[i]),'center_first_y_mm':float(h.y*1000),'nose_tip_profile_123_exact':True})
        return {'selected_N1':1.,'default_purse':0.,'attachment':attach,'states':states}
    finally:
        nk.value=1.;pk.value=0.;bpy.context.view_layer.update();w.scene=prev
