"""Hash-pinned native facial groom replay, exact address/frame custody.
No source images, no nearest reprojection, no artistic recomputation.
Actual integrated physical and opaque verification follows replay.
"""
from __future__ import annotations
import json,hashlib,sys
from pathlib import Path
import numpy as np
from d48_facial_flow import _read,choose,mesh,FACE,SUPPORT,sha
LAYERS=('Scalp','Brows','Lashes')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def mark(o,P,R,N,A):
    return {'count':len(P),'positions':sha(P),'radii':sha(R),'lengths':sha(N),'attrs':{k:sha(x)for k,x in A.items()},'matrix':sha(np.asarray(o.matrix_world,dtype='<f8')),'materials':[[m.link,m.material.name if m.material else None]for m in o.material_slots]}
def get(sc,p,k):return sc.objects[p+' | '+k+' • strand groom']
def hosts(scene,prefix):
    choose(scene);assert prefix+' | '+SUPPORT not in scene.objects,'Expected unified native carrier'
    V,T=mesh(scene.objects[prefix+' | '+FACE]);H={}
    for k in LAYERS:
        o=get(scene,prefix,k);P,R,N,A=_read(o);ids=np.unique(A['d33_attach_triangle'][:,0]);assert not np.any(A.get('d33_attach_owner',np.zeros(len(P),np.int32)));H[k]=(ids.astype('<i4'),T[ids].astype('<i4'),V[T[ids]].astype('<f8'))
    return H
def apply_selected_groom(scene,prefix,config):
    c=json.loads(Path(config).read_text())if isinstance(config,(str,Path))else dict(config);p=Path(c['payload']);m=Path(c['manifest']);assert digest(p)==c['payload_sha']and digest(m)==c['manifest_sha'];manifest=json.loads(m.read_text());z=np.load(p,allow_pickle=False);selected=tuple(c['layers']);assert selected and len(set(selected))==len(selected) and set(selected)<=set(('Brows','Lashes'))
    choose(scene);native=hosts(scene,prefix);old={};planned={}
    for k in LAYERS:
        o=get(scene,prefix,k);assert o.data.users==1 and len(o.users_scene)==1 and o.parent is None and not o.modifiers and not o.animation_data and o.data.surface is None
        P,R,N,A=_read(o);old[k]=(P,R,N,A);assert mark(o,P,R,N,A)==manifest['old'][k],('Old native groom changed',k)
        ids,rows,coords=native[k]
        assert np.array_equal(ids,z[k+'_host_ids'])and np.array_equal(rows,z[k+'_host_rows'])and np.array_equal(coords,z[k+'_host_coords']),('Actual host triangle identity or world geometry changed',k)
        if k not in selected:continue
        Q=z[k+'_position'];S=z[k+'_radius'];L=z[k+'_lengths'];assert Q.dtype==P.dtype and S.dtype==R.dtype and Q.shape==P.shape and S.shape==R.shape and np.array_equal(L,N)and np.array_equal(Q[:,:3],P[:,:3])and np.array_equal(S[:,:3],R[:,:3])and np.array_equal(S[:,-1],R[:,-1])
        assert sha(Q)==manifest['selected'][k]['positions']and sha(S)==manifest['selected'][k]['radii'];planned[k]=(Q,S)
    for k,(Q,S)in planned.items():
        o=get(scene,prefix,k);d=o.data;P,R,N,A=old[k];d.attributes['position'].data.foreach_set('vector',Q.reshape(-1,3).ravel());d.attributes['radius'].data.foreach_set('value',S.ravel());d.update_tag();v,r,n,a=_read(o);assert np.array_equal(v,Q)and np.array_equal(r,S)and np.array_equal(n,N)and all(np.array_equal(a[x],A[x])for x in A if x not in ('position','radius'))
        assert mark(o,v,r,n,a)==manifest['selected'][k]
    for k in LAYERS:
        if k not in selected:
            o=get(scene,prefix,k);assert mark(o,*_read(o))==manifest['old'][k]
    return {'decision':'PASS','selected':list(selected),'payload_sha':c['payload_sha'],'manifest_sha':c['manifest_sha'],'native_selected':{k:manifest['selected'][k]for k in selected},'all_host_rows_coords_exact':True,'roots_first3_exact':True,'other_groom_exact':True,'limitation':'Native replay only; actual integrated old-pose/physical/opaque verification required, no dynamics.'}
