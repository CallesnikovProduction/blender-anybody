from __future__ import annotations
import bpy,numpy as np,sys,json,hashlib
from pathlib import Path
for parent in Path(__file__).resolve().parents:
    for q in (parent/'tools',parent/'repo'/'tools'):
        if (q/'day-3-4/groom/d34_layered_hair.py').is_file():
            for z in ('day-3-3/groom','day-3-4/groom','day-3-9/groom','day-3-2/groom'):sys.path.insert(0,str(q/z))
            break
    else:continue
    break
from d34_layered_hair import Carrier,ROLES,FACE,SUPPORT,choose,contacts,stats
from d39_brow_infill import _read
from d39_lash_transport import _probe
from d33_facial_groom import Surface
from d32_aperture_groom_probe import mesh
def sha(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()
def cfg(c):return json.loads(Path(c).read_text())if isinstance(c,(str,Path))else dict(c)
def obj(s,p,n):return s.objects[p+' | '+n]
def allmesh(s,p):
    choose(s);return {n:mesh(obj(s,p,n))for n in ROLES if p+' | '+n in s.objects}
def unit(x):
    n=np.linalg.norm(x,axis=1);assert np.all(n>1e-12);return x/n[:,None]
def frames(tri,facial):
    u=unit(tri[:,1]-tri[:,0]);n=unit(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]));
    if facial:n[n[:,1]>0]*=-1
    v=np.cross(n,u);return np.stack((u,v,n),axis=2)
def mapped(old,new,c):
    if SUPPORT in old and SUPPORT not in new:
        m=cfg(c['unified_map'])['apply_unified'];V,T=new[FACE];assert np.array_equal(T,np.asarray(m['unified_triangles']));maps={}
        for k,r in enumerate((FACE,SUPPORT)):
            v,t=old[r];q=m['roles'][r];vm=np.asarray(q['old_vertex_to_unified'],int);tm=np.asarray(q['old_triangle_to_unified'],int);assert vm.shape==(len(v),)and tm.shape==(len(t),)and np.array_equal(T[tm],vm[t]);maps[k]=(FACE,vm,tm,0)
        return maps
    assert (SUPPORT in old)==(SUPPORT in new);maps={}
    for k,r in enumerate((FACE,SUPPORT)):
        if r not in old:continue
        v,t=old[r];w,u=new[r];assert v.shape==w.shape and np.array_equal(t,u);maps[k]=(r,np.arange(len(v)),np.arange(len(t)),k)
    return maps

def plan_layer(label,source_obj,target_obj,old,new,maps,c):
    P0,R0,N0,A0=_read(source_obj);P,R,N,A=_read(target_obj);assert np.array_equal(P[:,:3],P0[:,:3])and np.array_equal(R,R0)and np.array_equal(N,N0)and set(A)==set(A0)and all(np.array_equal(A[k],A0[k])for k in A if k not in ('position','d33_attach_triangle','d33_attach_owner'))
    assert source_obj.matrix_world==target_obj.matrix_world and [x.material for x in source_obj.material_slots]==[x.material for x in target_obj.material_slots]and [x.link for x in source_obj.material_slots]==[x.link for x in target_obj.material_slots]
    oi=A0['d33_attach_triangle'][:,0].astype(int);own=A0['d33_attach_owner'][:,0].astype(int)if 'd33_attach_owner'in A0 else np.zeros(len(P),int);ni=A['d33_attach_triangle'][:,0].astype(int);no=A['d33_attach_owner'][:,0].astype(int)if 'd33_attach_owner'in A else np.zeros(len(P),int)
    t0=np.empty((len(P),3,3),float);t1=np.empty_like(t0)
    for k,r in enumerate((FACE,SUPPORT)):
        I=np.flatnonzero(own==k)
        if not len(I):continue
        role,vm,tm,owner=maps[k];V,T=old[r];v,t=new[role];assert np.array_equal(ni[I],tm[oi[I]])and np.all(no[I]==owner)and np.array_equal(t[ni[I]],vm[T[oi[I]]]);t0[I]=V[T[oi[I]]];t1[I]=v[t[ni[I]]]
    host_delta=np.linalg.norm(t1-t0,axis=2).max(1);ch=host_delta>1e-8 if SUPPORT in old and SUPPORT not in new else np.any(t0!=t1,axis=(1,2));iflash=label=='Lashes';assert not(iflash and np.any(ch)and not c.get('allow_lash_frame',False)), 'Unapproved moved lash hosts; use exact E5 dependent similarity or HOLD'
    b=A['d33_attach_bary'];q0=np.sum(t0*b[:,:,None],1);q1=np.sum(t1*b[:,:,None],1);F0=frames(t0,label!='Scalp');F1=frames(t1,label!='Scalp');rot=F1@np.transpose(F0,(0,2,1));assert np.min(np.linalg.det(rot))>.999999
    out=P.copy();out[ch]=(q1[ch,None,:]+np.einsum('nkj,nij->nki',P[ch].astype(float)-q0[ch,None,:],rot[ch])).astype('<f4');assert np.array_equal(P[~ch],out[~ch])
    if label=='Scalp':local=A['d33_attach_local_offset'];e0=q0+np.einsum('nij,nj->ni',F0,local);e1=q1+np.einsum('nij,nj->ni',F1,local)
    else:ins=A['d33_attach_inset'];e0=q0-F0[:,:,2]*ins;e1=q1-F1[:,:,2]*ins
    err0=np.linalg.norm(e0-P[:,0],axis=1)*1000;err1=np.linalg.norm(e1-out[:,0],axis=1)*1000;assert err0.max()<.001 and err1.max()<.001
    arc=lambda p:np.linalg.norm(np.diff(p.astype(float),axis=1),axis=2).sum(1);le=float(np.max(abs(arc(P)-arc(out)))*1000);assert le<.001
    shift=np.linalg.norm(out-P,axis=2)*1000;move=float(shift.max());assert move<=float(c.get('max_shaft_move_mm',35.)),('large rigid host shaft shift',label,move)
    return out,R,N,A,{'changed_curves':int(ch.sum()),'unchanged_weld_only_curves':int(np.count_nonzero((host_delta>0)&~ch)),'old_new_root_replay_max_mm':[float(err0.max()),float(err1.max())],'max_root_move_mm':float(shift[:,0].max()),'max_point_move_mm':move,'arc_error_mm':le,'position_sha256':sha(out),'radius_sha256':sha(R),'root_frame_rotation_deg_max':float(np.max(np.degrees(np.arccos(np.clip((np.trace(rot,axis1=1,axis2=2)-1)/2,-1,1)))))}

def apply_frame_transport(scene,prefix,config):
    c=cfg(config);source=next(s for s in bpy.data.scenes if s.name.startswith(f"{int(c['source_scene_index']):02d} |"));sp=c['source_prefix'];old=allmesh(source,sp);new=allmesh(scene,prefix);maps=mapped(old,new,c);roles=tuple(new);F=Surface([obj(scene,prefix,FACE)]);S=Carrier([obj(scene,prefix,n)for n in roles if n in ROLES[:5]]);E=Carrier([obj(scene,prefix,n)for n in ROLES[5:]]);X=Carrier([obj(scene,prefix,n)for n in roles]);result={};payload={};okay=True
    for k in ('Scalp','Brows','Lashes'):
        n=k+' • strand groom';o=obj(scene,prefix,n);assert len(o.users_scene)==1 and o.data.users==1 and not o.modifiers and o.data.surface is None and not o.parent
        P,R,N,A,h=plan_layer(k,obj(source,sp,n),o,old,new,maps,c);payload[k]=(P,R,N,A)
        if k=='Scalp':
            roots=[];lost=[];bad=[];ax=[];cap=[]
            for i,(p,r)in enumerate(zip(P,R)):
                if i%5000==0:print('D45_M2_SCALP_HOST_CONTACT',i,len(P),flush=True)
                sg,*_=S.sign(p[0]);roots.append(sg*1000)
                if sg>.0001 or sg<-.001:bad.append(i)
                if not S.hit(p[0],p[1]):lost.append(i)
                if E.hit(p[0],p[1]):ax.append((i,0))
                if not E.capsule(p[0],p[1],float(max(r[:2]))):cap.append((i,0))
                a,b=contacts(p,r,X);ax.extend((i,j)for j in a);cap.extend((i,j)for j in b)
            q={'bad_roots':len(bad),'lost':len(lost),'axis':len(ax),'capsule':len(cap),'root_signed_mm':stats(roots),'examples':[ax[:10],cap[:10]]}
        else:
            f=_probe(P,R,F,S,E);q={'bad_roots':int(f['root_signed_mm'][1]>=0),'lost':len(f['lost']),'axis':len(f['axis']),'capsule':len(f['cap']),'root_signed_mm':f['root_signed_mm'],'min_skin_mm':f['min_skin_mm'],'min_eye_mm':f['min_eye_mm'],'examples':[sorted(f['axis'])[:10],sorted(f['cap'])[:10]]}
        okay=okay and not any(q[z]for z in ('bad_roots','lost','axis','capsule'));result[k]=h|{'physical':q};print('D45_FRAME_REBIND',k,result[k],flush=True)
    result['decision']='PASS'if okay else'HOLD'
    if not okay:return result
    for k,(P,R,N,A)in payload.items():
        o=obj(scene,prefix,k+' • strand groom');o.data.attributes['position'].data.foreach_set('vector',P.reshape(-1,3).ravel());o.data.update_tag();p,r,n,b=_read(o);assert np.array_equal(p,P)and np.array_equal(r,R)and np.array_equal(n,N)and all(np.array_equal(b[k],A[k])for k in A if k!='position')
    return result
