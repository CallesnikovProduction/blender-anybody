"""Editable coupled anatomical field on the unified carrier, with native guards."""
from __future__ import annotations
import bpy, numpy as np, json, hashlib, itertools, sys
from pathlib import Path
for p in Path(__file__).resolve().parents:
    d=p/'day-4-2/anatomy'
    if (d/'refine_native.py').is_file():sys.path.insert(0,str(d));break
else:raise RuntimeError('Native witness helper not found')
import refine_native as R
F=R.F
KEY='D43 | Unified mandibular continuity study'
def hashfile(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def apply_field(scene,prefix,config,selected=1.):
    assert scene.name.startswith('30 |')
    bpy.context.window.scene=scene;bpy.context.view_layer.update();o=scene.objects[prefix+' | '+F]
    assert prefix+' | '+R.S not in scene.objects and o.data.users==1 and set(o.users_scene)=={scene}
    c=config;assert hashfile(c['field_path'])==c['field_sha256'] and hashfile(c['native_path'])==c['native_sha256']
    ar=np.load(c['native_path']);file=np.load(c['field_path']);D=np.asarray(file[c.get('delta_key','delta')],float)
    P,T,M,N=R.native(o,True);assert np.array_equal(P,ar['P']) and np.array_equal(T,ar['T']) and np.array_equal(M,ar['M'])
    assert D.shape==P.shape and np.all(np.isfinite(D)) and np.max(np.linalg.norm(D,axis=1))<=c['max_delta_m']
    locked=ar['protected_vertices'];assert np.all(D[locked]==0)
    key=o.data.shape_keys.key_blocks;assert KEY not in key
    oldcoords={k.name:np.asarray([tuple(v.co) for v in k.data]) for k in key};orig=np.asarray([tuple(v.co) for v in o.data.vertices]);attrs={x.name:R.attrvals(x)[1] for x in o.data.attributes if not x.name.startswith('.') and x.name not in ('position',) and x.data_type in ('FLOAT','FLOAT_VECTOR','BYTE_COLOR','FLOAT_COLOR','INT','BOOLEAN','FLOAT2')}
    saved={k.name:k.value for k in key if k.name!='Basis'}
    assert all(k.relative_key.name=='Basis' for k in key)
    other={ob.name:R.tree(R.native(ob))for ob in scene.objects if ob.type=='MESH' and ob!=o}
    states=[saved|dict(zip([c['key_names']['N1'],c['key_names']['purse']],v))for v in itertools.product((0.,.5,1.),repeat=2)]
    for k in saved:
        if k not in (c['key_names']['N1'],c['key_names']['purse']):states.extend(saved|{k:x}for x in (0.,.5,1.))
    def snapshot():
        z=R.native(o,True);tree=R.tree(z);selfs=R.nonincident(tree,z[1]);contacts={name:set(tree.overlap(t))for name,t in other.items()};w=R.witnesses({F:z},{F:tree},c)
        return z,selfs,contacts,w
    base=[]
    for state in states:
        for k,v in state.items():key[k].value=v
        bpy.context.view_layer.update();base.append(snapshot())
    for k,v in saved.items():key[k].value=v
    bpy.context.view_layer.update();assert np.array_equal(R.native(o)[0],P)
    previous_active=o.active_shape_key_index
    new=o.shape_key_add(name=KEY,from_mix=False);new.data.foreach_set('co',(oldcoords['Basis']+D).astype(np.float32).ravel());new.relative_key=key['Basis'];new.slider_min=0;new.slider_max=1
    results=[];T0=T; ed=R.edges(T0); target=np.asarray([ed[tuple(e)] for e in c['target_edges']],dtype=int); affected=np.linalg.norm(D,axis=1)>1e-12; affected_tri=affected[T0].any(1); adjacent=np.asarray([v for v in ed.values() if len(v)==2 and affected_tri[v].any()],dtype=int)
    try:
        for state,(z0,s0,c0,w0) in zip(states,base):
            for k,v in state.items():key[k].value=v
            for v in (0.,.5,1.,0.):
                new.value=v;bpy.context.view_layer.update();z,ss,cc,w=snapshot()
                assert np.array_equal(z[1],T0) and np.array_equal(z[2],M)
                assert ss==s0,('self regression',state,v,len(ss-s0),len(s0-ss))
                assert all(cc[n]==c0[n]for n in cc),('external contact drift',state,v,[(n,len(cc[n]-c0[n]),len(c0[n]-cc[n]))for n in cc if cc[n]!=c0[n]])
                R.witness_equal(w0,w,np.arange(len(T0)),1e-7)
                p0=z0[0];p=z[0];err=float(np.max(np.linalg.norm((p-p0)-D*v,axis=1)));assert err<1e-7 and np.array_equal(p[locked],p0[locked])
                q0=p0[T0];q=p[T0];n0=np.cross(q0[:,1]-q0[:,0],q0[:,2]-q0[:,0]);n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);a0=np.linalg.norm(n0,axis=1);a=np.linalg.norm(n,axis=1);ratio=a/a0;dots=np.einsum('ij,ij->i',n0,n)/(a0*a)
                assert np.min(ratio)>=c.get('area_min',.65) and np.max(ratio)<=c.get('area_max',1.55) and np.min(dots)>=c.get('normal_dot_min',.95)
                def angles(n, aa, pairs):
                    u=n/aa[:,None];return np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',u[pairs[:,0]],u[pairs[:,1]]),-1,1)))
                aa0=angles(n0,a0,adjacent);aa1=angles(n,a,adjacent);ta0=angles(n0,a0,target);ta1=angles(n,a,target)
                growth=float(np.max(aa1-aa0));gain=float(np.percentile(ta0,95)-np.percentile(ta1,95))
                assert growth<=c['max_growth_deg']+1e-4 and not np.any((aa1>90)&(aa0<=90))
                if state==saved and v==1:assert gain>=c['min_target_p95_gain_deg']-1e-4
                if v==0:assert np.array_equal(p,p0) and np.array_equal(z[3],z0[3])
                results.append({'state':state,'value':v,'field_error_m':err,'min_area_ratio':float(ratio.min()),'max_area_ratio':float(ratio.max()),'min_normal_dot':float(dots.min()),'contact_exact':True,'witness_exact':True,'max_dihedral_growth_deg':growth,'target_p95_gain_deg':gain})
        for k,v in saved.items():key[k].value=v
        new.value=selected;bpy.context.view_layer.update();o.active_shape_key_index=previous_active
        assert np.array_equal(np.asarray([tuple(v.co) for v in o.data.vertices]),orig)
        assert all(np.array_equal(np.asarray([tuple(v.co) for v in key[k].data]),oldcoords[k])for k in oldcoords)
        assert all(np.array_equal(R.attrvals(o.data.attributes[n])[1],v)for n,v in attrs.items())
        assert not o.data.has_custom_normals
        return {'states':results,'state_count':len(results),'max_field_error_m':max(x['field_error_m'] for x in results),'selected':selected,'key':KEY,'moved_vertices':int(np.count_nonzero(np.linalg.norm(D,axis=1)>1e-12)),'max_delta_m':float(np.max(np.linalg.norm(D,axis=1)))}
    except:
        for k,v in saved.items():key[k].value=v
        new.value=0;bpy.context.view_layer.update();raise
