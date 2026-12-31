"""Cold native payload + 9 pose states for exact strand-only style candidate."""
from pathlib import Path
import bpy,sys,json,argparse,hashlib,numpy as np
from mathutils import Vector
h=Path(__file__).resolve().parent;sys.path.insert(0,str(h));from d44_coherent_bundles import _imports,sha;_imports()
from d34_layered_hair import Carrier,ROLES,FACE,SUPPORT,choose
from d39_brow_infill import _read
from d39_lash_transport import _probe
from d33_facial_groom import Surface
from d32_aperture_groom_probe import mesh
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
N='D36 | Neutral tissue continuity';P='D36 | Gentle purse • static pose'
def snap(scene,prefix,states):
    choose(scene);get=lambda n:scene.objects[prefix+' | '+n];roles=tuple(r for r in ROLES if r!=SUPPORT or prefix+' | '+SUPPORT in scene.objects)
    K=get(FACE).data.shape_keys.key_blocks;original=(K[N].value,K[P].value);values=[]
    for n,p in states:
        K[N].value=n;K[P].value=p;choose(scene);values.append({r:mesh(get(r))for r in roles})
    K[N].value,K[P].value=original;choose(scene)
    payload={k:_read(get(k+' • strand groom'))for k in ('Scalp','Brows','Lashes')}
    marks={k:([x.material.name if x.material else None for x in get(k+' • strand groom').material_slots],[x.link for x in get(k+' • strand groom').material_slots],tuple(tuple(v)for v in get(k+' • strand groom').matrix_world),get(k+' • strand groom').data.surface is None)for k in payload}
    return values,payload,marks,roles
def boxes(b,c):
    out=[];moved={}
    for k,(x,t)in b.items():
        y,u=c[k];assert x.shape==y.shape and np.array_equal(t,u)
        I=np.flatnonzero(np.any(x[t]!=y[u],axis=(1,2)))
        if len(I):
            a=x[t[I]];z=y[u[I]];out.append((np.minimum(a.min(1),z.min(1)),np.maximum(a.max(1),z.max(1))));moved[k]=len(I)
    return out,moved
def ids(P,R,boxes):
    a=P[:,:-1].reshape(-1,3);b=P[:,1:].reshape(-1,3);r=np.maximum(R[:,:-1],R[:,1:]).ravel();lo=np.minimum(a,b)-r[:,None]-2e-7;hi=np.maximum(a,b)+r[:,None]+2e-7;m=np.zeros(len(lo),bool)
    for x,y in boxes:
        I=np.flatnonzero(np.all((lo<=y.max(0))&(hi>=x.min(0)),1))
        for k in range(0,len(I),512):
            J=I[k:k+512];m[J[np.any(np.all((lo[J,None,:]<=y[None,:,:])&(hi[J,None,:]>=x[None,:,:]),2),1)]]=True
    return np.flatnonzero(m)
def roots_and_swept(k,P,R,F,S,E,X,box):
    root=[];lost=[];ax=[];cap=[];K=P.shape[1]-1;I=ids(P,R,box)
    for i,p in enumerate(P):
        if k=='Scalp':
            sg,*_=S.sign(p[0]);root.append(sg*1000)
            if not S.hit(p[0],p[1]):lost.append(i)
        else:
            q=Vector(p[0]);hit,n,_,_=F.nearest(q);n=n if n.y<=0 else -n;root.append((q-hit).dot(n)*1000)
            if not F.axis(p[0],p[1]):lost.append(i)
    for ii in I:
        i,j=divmod(int(ii),K);a,b=P[i,j:j+2];r=float(max(R[i,j:j+2]));C=X if j else E
        if C.hit(a,b):ax.append((i,j))
        if not C.capsule(a,b,r):cap.append((i,j))
    z=np.asarray(root);bad=((z>.10)|(z<-1.))if k=='Scalp'else(z>=0)
    return {'roots':len(P),'root_signed_mm':[float(z.min()),float(z.max())],'bad_roots':int(bad.sum()),'lost_exit':len(lost),'swept_actual_segment_count':int(len(I)),'axis':len(ax),'capsule':len(cap),'examples':[ax[:10],cap[:10]]}
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--baseline',required=True);a.add_argument('--baseline-sha',required=True);a.add_argument('--candidate',required=True);a.add_argument('--candidate-sha',required=True);a.add_argument('--build-report',required=True);a.add_argument('--out',required=True);a.add_argument('--scene',type=int,default=31);a.add_argument('--prefix',default='D44');p=a.parse_args(sys.argv[sys.argv.index('--')+1:]);assert digest(p.baseline)==p.baseline_sha and digest(p.candidate)==p.candidate_sha and Path(bpy.data.filepath).resolve()==Path(p.baseline).resolve()
 states=[(1.,0.)]+[(n,p)for n in (0.,.5,1.)for p in (0.,.5,1.)if(n,p)!=(1.,0.)]
 getscene=lambda:next(s for s in bpy.data.scenes if s.name.startswith(f'{p.scene:02d} |'))
 A,old,M,roles=snap(getscene(),p.prefix,states);bpy.ops.wm.open_mainfile(filepath=str(Path(p.candidate).resolve()),load_ui=True,use_scripts=False)
 scene=getscene();B,new,Z,roles1=snap(scene,p.prefix,states);assert M==Z and roles==roles1 and all(all(all(np.array_equal(x,y)for x,y in zip(a[r],b[r]))for r in roles)for a,b in zip(A,B))
 for k in old:
    X,R,L,aa=old[k];Y,S,C,bb=new[k];assert np.array_equal(R,S)and np.array_equal(L,C)and set(aa)==set(bb)and all(np.array_equal(aa[z],bb[z])for z in aa if k!='Scalp'or z!='position')
    assert np.array_equal(X,Y)if k!='Scalp'else np.array_equal(X[:,:3],Y[:,:3])
 build=json.loads(Path(p.build_report).read_text());assert build['decision']=='PASS'and build['position_sha256']==sha(new['Scalp'][0])and build['radius_sha256']==sha(new['Scalp'][1])
 get=lambda n:scene.objects[p.prefix+' | '+n];K=get(FACE).data.shape_keys.key_blocks
 # Full selected physical certificate transfers only from exact matching saved
 # native position/radius and evaluated actual whole carrier arrays.
 choose(scene);C=Carrier([get(r)for r in roles]);assert C.marks==build['carrier_mesh_hashes']
 result={'input_sha256':p.candidate_sha,'source_sha256':p.baseline_sha,'source_groom_payload_exact_except_scalp_positions':True,'all9_mesh_world_arrays_exact_source':True,'root_first3_exact':True,'cold_full_selected_certificate_identical':True,'native_states':[]}
 for i,(n,q)in enumerate(states):
    K[N].value=n;K[P].value=q;choose(scene);F=Surface([get(FACE)]);S=Carrier([get(r)for r in roles if r in ROLES[:5]]);E=Carrier([get(r)for r in ROLES[5:]]);X=Carrier([get(r)for r in roles]);bx,moved=boxes(B[0],B[i]);r={k:roots_and_swept(k,*new[k][:2],F,S,E,X,bx)for k in new}
    ok=not any(x[a]for x in r.values()for a in ('bad_roots','lost_exit','axis','capsule'))
    row={'N1':n,'purse':q,'moved_triangles':moved,'groom':r,'decision':'PASS'if ok else'HOLD'};result['native_states'].append(row);print('D44_COLD_STATIC',i,row,flush=True)
    if not ok:break
 K[N].value=1;K[P].value=0;choose(scene)
 result['decision']='PASS'if len(result['native_states'])==9 and all(x['decision']=='PASS'for x in result['native_states'])else'HOLD';out=Path(p.out);assert not out.exists();out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');assert digest(p.baseline)==p.baseline_sha and digest(p.candidate)==p.candidate_sha;print('D44_COLD_STATIC_COMPLETE',result['decision'],flush=True)
