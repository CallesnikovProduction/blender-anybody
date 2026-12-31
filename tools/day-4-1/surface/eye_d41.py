"""D41 opaque envelope eye: explicit reduced optical approximation, not physiology.
Keeps existing outer sclera and corneal FRONT geometry. Assigns a shared dielectric
material with native bore-anchored pigment fields. No refraction, painted highlight,
view-dependent fill or geometry edit. Prior inner layers remain editable but are
inactive/transparent only in isolated target scene. Generic Blender 4.3 source.
"""
import bpy,sys,numpy as np
from pathlib import Path
for p in Path(__file__).resolve().parents:
    for q in (p/'day-3-9/surface',p/'repo/tools/day-3-9/surface'):
        if (q/'surface_d39.py').is_file():sys.path.insert(0,str(q));break
    else:continue
    break
else:raise RuntimeError('Missing native shader helper')
import surface_d39 as S
m2=S.m2
FIELDS=('EyeCoord','IrisRadius','PupilRadius','Anterior')

def _params(config):
    p=dict(config);keys={'sclera_rgb','iris_dark_rgb','iris_light_rgb','iris_inner_rgb','pupil_rgb','sclera_variation','sclera_roughness','iris_roughness','pupil_roughness','iris_feather_m','pupil_feather_m','ior','sclera_sss'};assert set(p)==keys
    for k in ('sclera_rgb','iris_dark_rgb','iris_light_rgb','iris_inner_rgb','pupil_rgb'):
        p[k]=tuple(float(x) for x in p[k]);assert len(p[k])==3 and all(.001<=x<=.8 for x in p[k])
    for k,(a,b) in {'sclera_variation':(.0,.25),'sclera_roughness':(.12,.45),'iris_roughness':(.065,.24),'pupil_roughness':(.065,.24),'iris_feather_m':(.00005,.0007),'pupil_feather_m':(.000025,.00035),'ior':(1.33,1.45),'sclera_sss':(0,.10)}.items():
        p[k]=float(p[k]);assert a<=p[k]<=b,k
    assert max(p['pupil_rgb'])<min(p['iris_dark_rgb']) and max(p['iris_light_rgb'])<min(p['sclera_rgb'])
    return p

def _world(o):return np.asarray([o.matrix_world@v.co for v in o.data.vertices],float)
def _mesh_signature(o):
    return (S._raw(o).tobytes(),S._tri(o),S._uv(o),np.asarray([q.vector[:] for q in o.data.corner_normals],np.float32).tobytes(),np.asarray(o.matrix_world,dtype=float).tobytes())
def _bore_contract(iris,sclera):
    """Projected native old iris annulus and true bore; never a source photo fit."""
    V=_world(iris);uv=np.zeros((len(V),2));count=np.zeros(len(V),int);layer=iris.data.uv_layers['D28_OPTICAL_UV'];assert len(layer.data)==len(iris.data.loops)
    for loop,x in zip(iris.data.loops,layer.data):uv[loop.vertex_index]+=np.asarray(x.uv);count[loop.vertex_index]+=1
    assert np.all(count>0);uv/=count[:,None];ru=np.linalg.norm(uv-.5,axis=1);inner=ru<=ru.min()+2e-5;assert inner.sum()>=100
    center=V[inner].mean(0);X=V[inner]-center;_,basis=np.linalg.eigh(X.T@X);n=basis[:,0]
    if n[1]>0:n=-n
    assert n[1]<-.98
    u=np.array([1.,0.,0.])-n*n[0];u/=np.linalg.norm(u);v=np.cross(n,u);v/=np.linalg.norm(v)
    if v[2]<0:v=-v
    A=np.column_stack((u,v));W=(V-center)@A;rad=np.linalg.norm(W,axis=1);theta=np.mod(np.arctan2(W[:,1],W[:,0]),2*np.pi);N=128;bins=np.mod(np.rint(theta*N/(2*np.pi)).astype(int),N)
    outer=np.full(N,np.nan);pupil=np.full(N,np.nan)
    for k in range(N):
        ii=bins==k
        if np.any(ii):outer[k]=rad[ii].max()
        jj=ii&inner
        if np.any(jj):pupil[k]=np.median(rad[jj])
    def fill(q):
        good=np.isfinite(q);assert good.sum()>=100;idx=np.where(good)[0];return np.interp(np.arange(N),np.r_[idx-N,idx,idx+N],np.r_[q[good],q[good],q[good]])
    outer,pupil=fill(outer),fill(pupil);assert np.min(outer)>np.max(pupil)+.001 and np.max(outer)<.012 and np.min(pupil)>.001
    # Smooth periodic radial envelope to avoid a 128-bin jagged contour.
    outer=(np.roll(outer,1)+2*outer+np.roll(outer,-1))/4.;pupil=(np.roll(pupil,1)+2*pupil+np.roll(pupil,-1))/4.
    SV=_world(sclera);globe=(SV.min(0)+SV.max(0))/2
    return center,A,n,globe,outer,pupil,int(inner.sum())

def _fields(o,contract,corneal=False):
    c,A,n,globe,outer,pupil,ni=contract;V=_world(o);xz=(V-c)@A;th=np.mod(np.arctan2(xz[:,1],xz[:,0]),2*np.pi);N=len(outer);idx=th*N/(2*np.pi);a=np.floor(idx).astype(int)%N;b=(a+1)%N;t=idx-np.floor(idx)
    R=(1-t)*outer[a]+t*outer[b];P=(1-t)*pupil[a]+t*pupil[b];assert np.all(R>P)
    # Model-space anterior half guard, not a view-dependent mask or painted shadow.
    dep=(V-globe)@n;g=np.clip((dep-.001)/.004,0,1);g=g*g*(3-2*g)
    if corneal:assert np.min(g)>.99
    return {'EyeCoord':np.column_stack((xz,np.zeros(len(V)))).astype(np.float32),'IrisRadius':R.astype(np.float32),'PupilRadius':P.astype(np.float32),'Anterior':g.astype(np.float32)}

def _write(o,prefix,fs):
    for k,a in fs.items():
        name=prefix+'_'+k;assert o.data.attributes.get(name) is None;d='FLOAT_VECTOR' if a.ndim==2 else 'FLOAT';q=o.data.attributes.new(name,d,'POINT');q.data.foreach_set('vector' if a.ndim==2 else 'value',a.reshape(-1))
    o.data.update()

def _material(prefix,p):
    mat=bpy.data.materials.new(prefix+' | Opaque ocular envelope • optical approximation');mat.use_nodes=True;mat.node_tree.nodes.clear();t=mat.node_tree;g=m2.G(t);m=g.m;v=g.v;mp=g.map;mix=g.mix
    rgba=lambda x:(*x,1.)
    Q=g.attr(prefix+'_EyeCoord','Vector');R=g.attr(prefix+'_IrisRadius');P=g.attr(prefix+'_PupilRadius');front=g.attr(prefix+'_Anterior');rad=v('LENGTH',Q,label='Native model bore radial distance (m)')
    im=mp(rad,m('SUBTRACT',R,p['iris_feather_m']),m('ADD',R,p['iris_feather_m']),1.,0.,'Soft real native iris envelope');pm=mp(rad,m('SUBTRACT',P,p['pupil_feather_m']),m('ADD',P,p['pupil_feather_m']),1.,0.,'Native pupil envelope')
    im=m('MULTIPLY',im,front,label='Anterior ocular pigment only');pm=m('MULTIPLY',pm,im)
    rr=mp(rad,P,R,0.,1.,'Actual annular tissue radius')
    # Achromatic / neutral warm-olive tissue variation on the native eye axis. No periodic graphic spokes.
    direction=v('NORMALIZE',Q);ann=g.N('ShaderNodeCombineXYZ','Slow annular optical tissue variation');g.I(ann,{'Z':m('MULTIPLY',rr,3.5)})
    field=v('ADD',v('MULTIPLY',direction,(11.,11.,0.)),ann.outputs['Vector']);fib=g.noise(field,1.,2.,.57,'Irregular radial iris tissue, no painted glints')
    cells=g.noise(v('MULTIPLY',Q,(2100.,2100.,0.)),1.,2.,.52,'Subtle irregular pigment cells')
    vary=m('MINIMUM',m('MAXIMUM',m('ADD',m('MULTIPLY',fib,.68),m('MULTIPLY',cells,.32)),.15),.88)
    iris=mix(vary,rgba(p['iris_dark_rgb']),rgba(p['iris_light_rgb']),'Native iris tissue body')
    warm=m('MULTIPLY',mp(rr,.0,.48,1.,0.,'Soft interior iris warmth, no black ring'),.30)
    iris=mix(warm,iris,rgba(p['iris_inner_rgb']),'Soft annular tissue depth cue (not painted shadow)')
    # Sclera low-amplitude local tissue variation; no veins, dark wedge or fixed lighting.
    sclNoise=g.noise(v('MULTIPLY',Q,(340.,340.,0.)),1.,2.,.53,'Broad subtle scleral tissue variation')
    tint=tuple(float(x)*q for x,q in zip(p['sclera_rgb'],(.91,.86,.83)))
    scl=mix(m('MULTIPLY',sclNoise,p['sclera_variation']),rgba(p['sclera_rgb']),rgba(tint),'Natural off-white sclera, not pure white')
    col=mix(im,scl,iris,'Continuous sclera / iris pigment without transmitting boundary')
    col=mix(pm,col,rgba(p['pupil_rgb']),'Opaque dark pupil approximation, no emission')
    rough=m('ADD',m('MULTIPLY',p['sclera_roughness'],m('SUBTRACT',1.,im)),m('MULTIPLY',p['iris_roughness'],im));rough=m('ADD',m('MULTIPLY',rough,m('SUBTRACT',1.,pm)),m('MULTIPLY',p['pupil_roughness'],pm))
    ss=m('MULTIPLY',p['sclera_sss'],m('SUBTRACT',1.,im));bs=g.N('ShaderNodeBsdfPrincipled','Single opaque curved ocular dielectric (no literal refraction)')
    g.I(bs,{'Base Color':col,'Roughness':rough,'IOR':p['ior'],'Specular IOR Level':.5,'Metallic':0.,'Transmission Weight':0.,'Subsurface Weight':ss,'Subsurface Radius':(1.,.55,.33),'Subsurface Scale':.00055,'Coat Weight':0.})
    out=g.N('ShaderNodeOutputMaterial','Native physical moving glints');g.I(out,{'Surface':bs.outputs['BSDF']});g.layout(out);mat.diffuse_color=rgba(p['sclera_rgb']);return mat

def _inactive(prefix):
    mat=bpy.data.materials.new(prefix+' | Inactive prior optical interior • transparent diagnostic');mat.use_nodes=True;t=mat.node_tree;t.nodes.clear();b=t.nodes.new('ShaderNodeBsdfTransparent');b.inputs['Color'].default_value=(1,1,1,1);o=t.nodes.new('ShaderNodeOutputMaterial');t.links.new(b.outputs['BSDF'],o.inputs['Surface']);return mat

def apply_eyes(scene,prefix='D41',config=None):
    assert prefix=='D41' and scene.name.startswith('28 |');p=_params(config);source=next(s for s in bpy.data.scenes if s.name.startswith('27 |'));bpy.context.window.scene=scene;bpy.context.view_layer.update()
    assert bpy.data.materials.get(prefix+' | Opaque ocular envelope • optical approximation') is None
    mat=_material(prefix,p);inactive=_inactive(prefix);report={};states={}
    for side in ('R','L'):
        roles={role:scene.objects[prefix+' | '+role+' '+side] for role in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle')}
        for role,o in roles.items():
            old=source.objects['D311 | '+role+' '+side];assert o.type=='MESH' and o.data!=old.data and o.data.users==1 and len(o.users_scene)==1 and o.users_scene[0]==scene and _mesh_signature(o)==_mesh_signature(old);states[o.name]=_mesh_signature(o)
        scl,cor,iris,pup=(roles[k] for k in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle'));assert len(scl.material_slots)==1 and len(cor.material_slots)==3 and len(iris.material_slots)==len(pup.material_slots)==1
        tags=cor.data.attributes['D28_OpticalBoundary'];assert tags.domain=='FACE' and tags.data_type=='INT';assert np.array_equal(np.asarray([z.value for z in tags.data]),np.asarray([x.material_index for x in cor.data.polygons]))
        contract=_bore_contract(iris,scl);c,A,n,globe,outer,pupil,ni=contract
        fs=_fields(scl,contract);fc=_fields(cor,contract,corneal=True)
        _write(scl,prefix,fs);_write(cor,prefix,fc)
        # Coincident exterior limbus geometry still exact; field equality follows shared native coordinates.
        from mathutils.kdtree import KDTree
        sv,cv=_world(scl),_world(cor);kd=KDTree(len(sv));
        for j,x in enumerate(sv):kd.insert(x,j)
        kd.balance();pairs=[]
        frontverts=sorted({v for q in cor.data.polygons if q.material_index==0 for v in q.vertices})
        for i in frontverts:
            _,j,d=kd.find(cv[i]);
            if d<=1e-7:pairs.append((i,j))
        assert len(pairs)>=100
        errors={k:max(float(np.linalg.norm(fc[k][i]-fs[k][j])) for i,j in pairs) for k in FIELDS};assert max(errors.values())<=2e-6,errors
        # No transmission path through the old FRONT/BACK interface; inactive layers are explicit and editable.
        scl.material_slots[0].material=mat;cor.material_slots[0].material=mat;cor.material_slots[1].material=inactive;cor.material_slots[2].material=inactive
        for o in (iris,pup):o.material_slots[0].material=inactive;o.hide_render=True
        for o in roles.values():assert _mesh_signature(o)==states[o.name],o.name
        report[side]={'native_pupil_ring_points':ni,'pupil_radius_model_mm':[float(pupil.min()*1000),float(np.median(pupil)*1000),float(pupil.max()*1000)],'iris_radius_model_mm':[float(outer.min()*1000),float(np.median(outer)*1000),float(outer.max()*1000)],'normal_axis':n.tolist(),'coincident_front_ring_points':len(pairs),'ring_field_max_error':errors,'all_geometry_exact':True,'inactive_roles':[iris.name,pup.name]}
    return {'variant':'Opaque native curved anterior envelope / reduced optical approximation; no literal refraction','config':p,'eyes':report,'materials':[mat.name,inactive.name],'geometry_changed':False,'back_collar':'Non-reflective transparent diagnostic layer, inactive old iris/pupil hidden in target only','gaze':'Old native iris/pupil bore registration; no gaze offset or dynamic claim','limitation':'No refracted iris depth or physiological chamber. Visually motivated simplified opaque eye; physical highlights still light/view dependent.'}
