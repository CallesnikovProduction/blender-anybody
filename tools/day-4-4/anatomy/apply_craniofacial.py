"""Apply one editable connected carrier field with strict native state guards.

The solver input and numeric field are externally supplied model-only data.
No images, registrations, actor dimensions, custom normals, or materials
are authored here. Historical carrier keys and other roles are not edited.
"""
from __future__ import annotations
import bpy,numpy as np,itertools,hashlib,sys,json
from pathlib import Path
def _helpers(config):
    if config.get('helper_path'):
        p=Path(config['helper_path']).resolve()
    else:
        p=next(d/'day-4-2/anatomy' for d in Path(__file__).resolve().parents if (d/'day-4-2/anatomy/refine_native.py').is_file())
    assert (p/'refine_native.py').is_file();sys.path.insert(0,str(p));import refine_native as R
    return R
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def quality(P,T,D,c,E,active_tri):
    q0=P[T];q=(P+D)[T]
    n0=np.cross(q0[:,1]-q0[:,0],q0[:,2]-q0[:,0]);n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);a0=np.linalg.norm(n0,axis=1);a=np.linalg.norm(n,axis=1)
    assert np.min(a)>1.e-12;ratio=a/a0;dots=np.einsum('ij,ij->i',n0,n)/(a0*a)
    u=np.stack((q0[:,1]-q0[:,0],q0[:,2]-q0[:,0]),axis=2);v=np.stack((q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=2)
    G=np.einsum('...ki,...kj->...ij',u,u);G2=np.einsum('...ki,...kj->...ij',v,v);C=np.linalg.inv(np.linalg.cholesky(G));ss=np.sqrt(np.maximum(0,np.linalg.eigvalsh(C@G2@np.swapaxes(C,-1,-2))))
    pairs=np.asarray([v for v in E.values()if len(v)==2 and active_tri[v].any()])
    def angles(n,a):
        u=n/a[:,None];return np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',u[pairs[:,0]],u[pairs[:,1]]),-1,1)))
    old=angles(n0,a0);new=angles(n,a);growth=float(np.max(new-old));assert not np.any((new>90)&(old<=90))
    report={'min_area_ratio':float(ratio.min()),'max_area_ratio':float(ratio.max()),'min_normal_dot':float(dots.min()),'principal_min':float(ss.min()),'principal_max':float(ss.max()),'max_dihedral_growth_deg':growth}
    assert report['min_area_ratio']>=c['area_min'] and report['max_area_ratio']<=c['area_max'] and report['min_normal_dot']>=c['normal_dot_min'] and report['principal_min']>=c['stretch_min'] and report['principal_max']<=c['stretch_max'] and growth<=c['max_growth_deg']+1.e-4,('physical triangle quality',report)
    return report
def apply_craniofacial(scene,prefix,config,selected=1.):
    c=config;R=_helpers(c);bpy.context.window.scene=scene;bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study'];bpy.context.view_layer.update()
    o=scene.objects[prefix+' | '+R.F];assert prefix+' | '+R.S not in scene.objects and o.data.users==1 and set(o.users_scene)=={scene} and not o.data.has_custom_normals and not o.modifiers
    assert np.array_equal(np.asarray(o.matrix_world),np.eye(4))
    assert sha(c['native_path'])==c['native_sha256'] and sha(c['field_path'])==c['field_sha256']
    ar=np.load(c['native_path']);f=np.load(c['field_path']);D=np.asarray(f['delta'],float);locked=np.asarray(f['locked'],int)
    P,T,M,N=R.native(o,True);assert np.array_equal(P,ar['P'])and np.array_equal(T,ar['T'])and np.array_equal(M,ar['M'])
    assert set(ar['protected_vertices'])<=set(locked) and np.all(D[locked]==0) and D.shape==P.shape and np.max(np.linalg.norm(D,axis=1))<=c['max_delta_mm']/1000.
    key=o.data.shape_keys.key_blocks;name=c['new_key'];assert name not in key and all(k.relative_key.name=='Basis'for k in key)
    coords={k.name:np.asarray([tuple(v.co)for v in k.data])for k in key};meta={k.name:(k.slider_min,k.slider_max,k.interpolation,k.relative_key.name,k.vertex_group,k.mute)for k in key}
    orig=np.asarray([tuple(v.co)for v in o.data.vertices]);attrs={x.name:(x.data_type,x.domain,R.attrvals(x)[1])for x in o.data.attributes if not x.name.startswith('.') and x.name!='position' and x.data_type in ('FLOAT','FLOAT_VECTOR','BYTE_COLOR','FLOAT_COLOR','INT','BOOLEAN','FLOAT2')}
    groups=[(g.name,g.lock_weight)for g in o.vertex_groups];weights=[[(g.group,g.weight)for g in v.groups]for v in o.data.vertices];EE=np.asarray([tuple(e.vertices)for e in o.data.edges]);loops=np.asarray([(l.vertex_index,l.edge_index)for l in o.data.loops]);slots=[(x.link,x.material)for x in o.material_slots];fallback=list(o.data.materials)
    saved={k.name:float(k.value)for k in key if k.name!='Basis'};assert all(saved[k]==0 for k in c['inactive_keys'])
    states=[saved|dict(zip([c['N1'],c['purse']],v))for v in itertools.product((0.,.5,1.),repeat=2)]
    for k in saved:
        if k not in (c['N1'],c['purse'],*c['inactive_keys']):states.extend(saved|{k:v} for v in (0.,.5,1.))
    others={ob.name:R.native(ob,True)for ob in scene.objects if ob.type=='MESH' and ob!=o};ot={n:R.tree(z)for n,z in others.items()}
    def snapshot():
        z=R.native(o,True);X=R.tree(z);ss=R.nonincident(X,z[1]);cc={n:set(X.overlap(v))for n,v in ot.items()};w=R.witnesses({R.F:z},{R.F:X},c)
        return z,ss,cc,w
    baseline=[]
    for state in states:
        for k,v in state.items():key[k].value=v
        bpy.context.view_layer.update();baseline.append(snapshot())
    for k,v in saved.items():key[k].value=v
    bpy.context.view_layer.update();assert np.array_equal(R.native(o)[0],P)
    active=o.active_shape_key_index;new=o.shape_key_add(name=name,from_mix=False);new.data.foreach_set('co',(coords['Basis']+D).astype(np.float32).ravel());new.relative_key=key['Basis'];new.slider_min=0.;new.slider_max=1.
    E=R.edges(T);active_tri=(np.linalg.norm(D,axis=1)>1e-12)[T].any(1);results=[]
    try:
        for state,(z0,ss0,cc0,w0) in zip(states,baseline):
            for k,v in state.items():key[k].value=v
            for v in (0.,.5,1.,0.):
                new.value=v;bpy.context.view_layer.update();z,ss,cc,w=snapshot()
                assert np.array_equal(z[1],T)and np.array_equal(z[2],M)
                assert ss==ss0,('self regression',state,v,len(ss-ss0),len(ss0-ss))
                assert all(cc[n]==cc0[n]for n in cc),('external contact drift',state,v,[(n,sorted(cc[n]-cc0[n]),sorted(cc0[n]-cc[n]))for n in cc if cc[n]!=cc0[n]])
                R.witness_equal(w0,w,np.arange(len(T)),1.e-7)
                p0=z0[0];p=z[0];err=float(np.max(np.linalg.norm(p-p0-D*v,axis=1)))
                assert err<1.e-7 and np.array_equal(p[locked],p0[locked])
                q=quality(p0,T,p-p0,c,E,active_tri)
                if v==0:assert np.array_equal(p,p0) and np.array_equal(z[3],z0[3])
                results.append({'state':state,'value':v,'field_error_m':err,'exact_contact':True,'exact_witness':True,**q})
        for k,v in saved.items():key[k].value=v
        new.value=selected;bpy.context.view_layer.update();o.active_shape_key_index=active
        assert np.array_equal(np.asarray([tuple(v.co)for v in o.data.vertices]),orig)
        assert all(np.array_equal(np.asarray([tuple(v.co)for v in key[k].data]),coords[k])and (key[k].slider_min,key[k].slider_max,key[k].interpolation,key[k].relative_key.name,key[k].vertex_group,key[k].mute)==meta[k]for k in coords)
        assert attrs.keys()=={x.name for x in o.data.attributes if not x.name.startswith('.') and x.name!='position' and x.data_type in ('FLOAT','FLOAT_VECTOR','BYTE_COLOR','FLOAT_COLOR','INT','BOOLEAN','FLOAT2')}
        for n,(t,d,z) in attrs.items():a=o.data.attributes[n];assert (a.data_type,a.domain)==(t,d)and np.array_equal(R.attrvals(a)[1],z)
        assert groups==[(g.name,g.lock_weight)for g in o.vertex_groups]and weights==[[(g.group,g.weight)for g in v.groups]for v in o.data.vertices]
        assert np.array_equal(EE,np.asarray([tuple(e.vertices)for e in o.data.edges]))and np.array_equal(loops,np.asarray([(l.vertex_index,l.edge_index)for l in o.data.loops]))
        assert slots==[(x.link,x.material)for x in o.material_slots]and fallback==list(o.data.materials)and not o.data.has_custom_normals
        for n,old in others.items():
            z=R.native(scene.objects[n],True);assert all(np.array_equal(a,b)for a,b in zip(z,old)),('unmodified role',n)
        return {'decision':'PASS','state_count':len(results),'states':results,'selected':selected,'key':name,'moved_vertices':int(np.count_nonzero(np.linalg.norm(D,axis=1)>1.e-12)),'max_delta_m':float(np.linalg.norm(D,axis=1).max()),'max_error_m':max(x['field_error_m']for x in results),'inactive_keys':c['inactive_keys']}
    except:
        for k,v in saved.items():key[k].value=v
        new.value=0;bpy.context.view_layer.update();raise
