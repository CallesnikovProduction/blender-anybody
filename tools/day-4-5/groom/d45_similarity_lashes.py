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
from d34_layered_hair import Carrier,ROLES,FACE,SUPPORT,choose
from d39_brow_infill import _read
from d39_lash_transport import _probe
from d33_facial_groom import Surface
from d32_aperture_groom_probe import mesh
def sha(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()
def cfg(c):return json.loads(Path(c).read_text())if isinstance(c,(str,Path))else dict(c)
def old_scene(c):return next(s for s in bpy.data.scenes if s.name.startswith(f"{int(c['source_scene_index']):02d} |"))
def obj(s,p,n):return s.objects[p+' | '+n]
def allmesh(s,p):
    choose(s);return {n:mesh(obj(s,p,n))for n in ROLES if p+' | '+n in s.objects}
def transform(x,cent,scale):return cent+scale*(x-cent)
def plan(source,sp,target,tp,c):
    old=allmesh(source,sp);new=allmesh(target,tp);s=float(c['scale']);assert s>0 and abs(s-1)<=.0800001 and abs(s-1)>.0001
    tol=2e-7;cent={k:np.asarray(v,float)for k,v in c['centers_world'].items()};assert set(cent)=={'R','L'}and all(v.shape==(3,)for v in cent.values());marks={}
    for side in 'RL':
        x=old['Scleral volume '+side][0];center=.5*(x.min(0)+x.max(0));assert np.linalg.norm(center-cent[side])<=tol,('unexpected globe center',side)
        for n in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle'):
            r=n+' '+side;a,t=old[r];b,u=new[r];assert a.shape==b.shape and np.array_equal(t,u);e=np.linalg.norm(transform(a,cent[side],s)-b,axis=1);assert e.max()<=tol,('non-uniform actual ocular role',r,float(e.max()));marks[r]=float(e.max()*1000)
    ao=obj(source,sp,'Lashes • strand groom');bo=obj(target,tp,'Lashes • strand groom');P,R,N,A=_read(ao);Q,rr,l,B=_read(bo)
    assert ao.matrix_world==bo.matrix_world and [x.material for x in ao.material_slots]==[x.material for x in bo.material_slots]and [x.link for x in ao.material_slots]==[x.link for x in bo.material_slots]and bo.data.surface is None and not bo.modifiers
    assert set(A)==set(B)and np.array_equal(N,l)
    idx=A['d33_attach_triangle'][:,0].astype(int);side=A['d33_side'][:,0];assert set(side)=={0,1};assert np.array_equal(idx,B['d33_attach_triangle'][:,0]);assert np.array_equal(A['d33_attach_bary'],B['d33_attach_bary']);assert np.array_equal(old[FACE][1][idx],new[FACE][1][idx]);assert np.all(P[side==0,0,0]<0)and np.all(P[side==1,0,0]>0)
    t0=old[FACE][0][old[FACE][1][idx]];t1=new[FACE][0][new[FACE][1][idx]];out=P.copy();host_max=0.
    for k,si in ((0,'R'),(1,'L')):
        I=np.flatnonzero(side==k);e=np.linalg.norm(transform(t0[I],cent[si],s)-t1[I],axis=2);assert e.max()<=tol,('lash host outside similarity plateau',si,float(e.max()));host_max=max(host_max,float(e.max()*1000));out[I]=transform(P[I].astype(float),cent[si],s).astype('<f4')
    rad=(R.astype(float)*s).astype('<f4');inset=(A['d33_attach_inset'].astype(float)*s).astype('<f4');q=np.sum(t1*A['d33_attach_bary'][:,:,None],1);norm=np.cross(t1[:,1]-t1[:,0],t1[:,2]-t1[:,0]);norm/=np.linalg.norm(norm,axis=1)[:,None];norm[norm[:,1]>0]*=-1;expect=q-norm*inset;err=np.linalg.norm(expect-out[:,0],axis=1)*1000;assert err.max()<.001
    arc=lambda p:np.linalg.norm(np.diff(p.astype(float),axis=1),axis=2).sum(1);le=float(np.max(abs(arc(out)-s*arc(P)))*1000);assert le<.001
    return {'old':(P,R,N,A),'target_current':(Q,rr,l,B),'new':(out,rad,inset),'ocular_role_similarity_max_error_mm':marks,'host_similarity_max_error_mm':host_max,'root_replay_max_mm':float(err.max()),'relative_arc_error_mm':le,'scale':s,'side_counts':[int((side==0).sum()),int((side==1).sum())]}
def physical(scene,p,P,R):
    choose(scene);F=Surface([obj(scene,p,FACE)]);S=Carrier([obj(scene,p,n)for n in ROLES[:5]if p+' | '+n in scene.objects]);E=Carrier([obj(scene,p,n)for n in ROLES[5:]]);q=_probe(P,R,F,S,E)
    return {'root_signed_mm':q['root_signed_mm'],'lost_exit':len(q['lost']),'axis':len(q['axis']),'capsule_or_uncertain':len(q['cap']),'min_sampled_skin_margin_mm':q['min_skin_mm'],'min_sampled_eye_margin_mm':q['min_eye_mm'],'axis_examples':sorted(q['axis'])[:15],'capsule_examples':sorted(q['cap'])[:15]}
def okay(q):return q['root_signed_mm'][1]<0 and not(q['lost_exit']or q['axis']or q['capsule_or_uncertain'])
def apply_similarity_lashes(scene,prefix,config):
    c=cfg(config);source=old_scene(c);sp=c['source_prefix'];r=plan(source,sp,scene,prefix,c);P,R,N,A=r.pop('old');Q,rr,l,B=r.pop('target_current');out,rad,inset=r.pop('new');assert all(np.array_equal(A[k],B[k])for k in A)and np.array_equal(P,Q)and np.array_equal(R,rr);q=physical(scene,prefix,out,rad);r.update({'physical':q,'position_sha256':sha(out),'radius_sha256':sha(rad),'inset_sha256':sha(inset),'relative_shape':'Uniform similarity exact, radius and inset scale with all shaft lengths; no other groom edits.','decision':'PASS'if okay(q)else'HOLD'});print('D45_E5_LASH_SIMILARITY',r,flush=True)
    if r['decision']!='PASS':return r
    o=obj(scene,prefix,'Lashes • strand groom');d=o.data;assert len(o.users_scene)==1 and d.users==1
    d.attributes['position'].data.foreach_set('vector',out.reshape(-1,3).ravel());d.attributes['radius'].data.foreach_set('value',rad.ravel());d.attributes['d33_attach_inset'].data.foreach_set('value',inset.ravel());d.update_tag();p,rr,l,C=_read(o);assert np.array_equal(p,out)and np.array_equal(rr,rad)and np.array_equal(C['d33_attach_inset'],inset)and np.array_equal(l,N)and all(np.array_equal(C[k],A[k])for k in A if k not in ('position','radius','d33_attach_inset'))
    o['attachment_contract']='Native static per-eye uniform similarity; same exact ordered triangle barycentric, scaled inset/radius/arc, tested pose states only.';return r

def verify_similarity_states(scene,prefix,config,states):
    c=cfg(config);source=old_scene(c);sp=c['source_prefix'];a=obj(source,sp,FACE).data.shape_keys.key_blocks;b=obj(scene,prefix,FACE).data.shape_keys.key_blocks;save0={x.name:x.value for x in a};save1={x.name:x.value for x in b};rep=[]
    try:
        for state in states:
            for k,v in state.items():
                assert k in b;b[k].value=float(v)
                if k in a:a[k].value=float(v)
            r=plan(source,sp,scene,prefix,c);P,R,N,A=r.pop('old');Q,rr,l,B=r.pop('target_current');out,rad,inset=r.pop('new');assert np.array_equal(Q,out)and np.array_equal(rr,rad)and np.array_equal(B['d33_attach_inset'],inset)and all(np.array_equal(B[k],A[k])for k in A if k not in ('position','radius','d33_attach_inset'));q=physical(scene,prefix,Q,rr);r.update({'values':state,'physical':q,'decision':'PASS'if okay(q)else'HOLD'});rep.append(r);print('D45_E5_LASH_POSE',r,flush=True)
    finally:
        for k,v in save0.items():a[k].value=v
        for k,v in save1.items():b[k].value=v
        choose(scene)
    return {'decision':'PASS'if all(r['decision']=='PASS'for r in rep)else'HOLD','states':rep}
