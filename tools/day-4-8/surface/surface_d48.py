"""Editable regional tissue complexion + independent soft orbital powder study.

Only scene-exclusive skin material copies and one native rest-space protection
field. No source pixels, light/camera-dependent pigment, geometry or ocular edits.
The exact inherited D46 closure remains a real rollback at both controls zero.
"""
import bpy,sys,numpy as np
from pathlib import Path
for p in Path(__file__).resolve().parents:
    for q in (p/'repo/tools/day-4-4/surface',p/'day-4-4/surface'):
        if (q/'surface_d44.py').is_file():sys.path.insert(0,str(q));break
    else:continue
    break
else:raise RuntimeError('Missing prior generic Surface helper')
import surface_d44 as H
M=H.M
FACE=H.FACE
FIELD='D48_ComplexionSafe'
TISSUE='D48 | Regional living complexion / 0 = inherited tissue'
POWDER='D48 | Warm soft orbital powder / 0 = inherited makeup'
OLDCTRL='D46 | Makeup and tissue controls'
OLDGROUP={'skin':'D46 | Microfurrow and outdoor cosmetic film','vermilion':'D46 | Vermilion chroma tissue','crease':'D46 | Accepted crease tissue'}
NEWGROUP={'skin':'D48 | Regional complexion and orbital powder','vermilion':'D48 | Inherited vermilion tissue','crease':'D48 | Inherited crease tissue'}

def _cfg(c):
    p=dict(c);keys={'complexion','powder','fade_m','perfusion_strength','perfusion_rgb','broad_gain','mid_gain','broad_scale','mid_scale','tzone_rough_drop','cheek_rough_add','tzone_spec_add','cheek_spec_drop','sss_gain','pore_distance_m','pore_strength','upper_width_m','core_width_m','lower_width_m','upper_cover','core_cover','lower_cover','upper_rgb','core_rgb','lower_rgb','powder_rough'}
    assert set(p)==keys,set(p)^keys
    vec={'perfusion_rgb','upper_rgb','core_rgb','lower_rgb'}
    for k in keys-vec:p[k]=float(p[k]);assert np.isfinite(p[k]),k
    for k in vec:p[k]=tuple(float(x)for x in p[k]);assert np.isfinite(p[k]).all(),k
    assert len(p['perfusion_rgb'])==3 and all(.65<=v<=1.18 for v in p['perfusion_rgb'])
    for k in ('upper_rgb','core_rgb','lower_rgb'):assert len(p[k])==4 and all(.018<=v<=.80 for v in p[k][:3]) and p[k][3]==1
    assert all(0<=p[k]<=1 for k in ('complexion','powder','perfusion_strength','pore_strength','upper_cover','core_cover','lower_cover'))
    assert .001<=p['fade_m']<=.007 and .05<=p['broad_gain']<=.35 and 0<=p['mid_gain']<=.18 and 30<=p['broad_scale']<=130 and 110<=p['mid_scale']<=300
    assert 0<=p['tzone_rough_drop']<=.13 and 0<=p['cheek_rough_add']<=.10 and 0<=p['tzone_spec_add']<=.12 and 0<=p['cheek_spec_drop']<=.10 and 0<=p['sss_gain']<=.055
    assert .000015<=p['pore_distance_m']<=.000065 and .007<=p['upper_width_m']<=.015 and .003<=p['core_width_m']<=p['upper_width_m'] and .002<=p['lower_width_m']<=.008 and .5<=p['powder_rough']<=.76
    return p

def _rest(o):
    m=o.data;q=m.attributes['D311_SkinRest'];assert q.domain=='POINT' and q.data_type=='FLOAT_VECTOR'
    r=np.empty(len(m.vertices)*3,np.float32);q.data.foreach_get('vector',r);return r.reshape(-1,3)
def _protected(o):
    m=o.data;names={'rim','upper_ring1','upper_ring2','lower_ring1','lower_ring2','contact_ring2','canthi'}
    ids={g.index for g in o.vertex_groups if g.name.startswith('E24 ') and g.name.split(' | ')[-1] in names};assert ids
    a={v.index for v in m.vertices if any(q.group in ids and q.weight>0 for q in v.groups)}
    return a|{i for poly in m.polygons if poly.material_index!=0 for i in poly.vertices}
def _guard_values(o,p,face):
    r=_rest(o);protected=_protected(o) if face else set()
    if face:
        assert protected;d=M._distance(M._edges(o.data,r.astype(float)),{i:0. for i in protected},limit=p['fade_m']);x=np.clip(d/p['fade_m'],0,1);x=x*x*(3-2*x);assert np.max(x[list(protected)])==0
    else:x=np.ones(len(r),float)
    return x.astype(np.float32),protected
def _guard(o,p,face,parent_map=None):
    m=o.data;assert FIELD not in m.attributes
    if parent_map is None or not face:x,protected=_guard_values(o,p,face)
    else:
        # Exact native append-only parent contract: compute the original field
        # on archived unified carrier, then prolong it to delivered children.
        # Do not let a denser geodesic graph silently change old values.
        old=next(s for s in bpy.data.scenes if s.name.startswith('34 |')).objects['D47 | '+FACE]
        oldx,_=_guard_values(old,p,True);R0=_rest(old);R1=_rest(o);n=len(R0);N=len(R1)
        w=parent_map['new_vertex_weights'];assert set(map(int,w))==set(range(n,N)) and np.array_equal(R1[:n],R0),'rest map old rows'
        x=np.empty(N,np.float32);x[:n]=oldx;weights=[{i:1.}for i in range(n)]
        for idx in range(n,N):
            row={int(i):float(q)for i,q in w[str(idx)]};assert row and all(0<=i<n and 0<=q<=1 for i,q in row.items()) and abs(sum(row.values())-1.)<1e-8
            weights.append(row);x[idx]=sum(q*float(oldx[i])for i,q in row.items())
            rr=sum((q*R0[i].astype(float)for i,q in row.items()),np.zeros(3));assert np.max(abs(rr-R1[idx]))<2e-8,('native rest prolongation',idx)
        T=np.asarray([tuple(q.vertices)for q in old.data.polygons],np.int32);U=np.asarray([tuple(q.vertices)for q in m.polygons],np.int32);par=np.asarray(parent_map['parent'],np.int32);b=np.asarray(parent_map['new_loop_parent_weights'],float)
        assert np.array_equal(U,np.asarray(parent_map['new_triangles'],np.int32)) and len(par)==len(U) and b.shape==(len(U),3,3) and np.min(par)>=0 and np.max(par)<len(T)
        assert np.isfinite(b).all() and np.min(b)>=-1e-9 and np.max(abs(b.sum(2)-1))<1e-8
        for fi,t in enumerate(U):
            q=T[par[fi]];assert m.polygons[fi].material_index==old.data.polygons[par[fi]].material_index
            for j,vi in enumerate(t):
                ww=weights[vi];assert set(ww)<=set(q) and max(abs(ww.get(int(v),0.)-b[fi,j,k])for k,v in enumerate(q))<1e-8
        protected=_protected(o);assert np.max(x[list(protected)])==0,'new protected corner spill'
    ai=m.attributes.active_index;a=m.attributes.new(FIELD,'FLOAT','POINT');a.data.foreach_set('value',x);m.attributes.active_index=ai;m.update()
    return {'vertices':len(x),'protected':len(protected),'nonzero':int((x>0).sum()),'full':int((x==1).sum()),'parent_prolongation':bool(face and parent_map is not None)}

def _replace(t,s,v):
    for l in list(s.links):t.links.remove(l)
    if isinstance(v,bpy.types.NodeSocket):t.links.new(v,s)
    else:s.default_value=v

def _modify(t,p):
    g=M.G(t);m=g.m;v=g.v;S=g.map
    def find(label):
        a=[n for n in t.nodes if n.label==label];assert len(a)==1,(label,len(a));return a[0]
    def attr(name):
        a=[n for n in t.nodes if n.type=='ATTRIBUTE' and n.attribute_name==name];assert len(a)==1,(name,len(a));return a[0]
    def ctl(name,value):
        n=g.N('ShaderNodeValue',name);n.name=name;n.outputs[0].default_value=value;return n.outputs[0]
    def source(s):
        return s.links[0].from_socket if s.is_linked else (tuple(s.default_value) if hasattr(s.default_value,'__len__') else s.default_value)
    def mixlike(n,c1,label):
        assert n.type=='MIX_RGB' and n.blend_type=='MIX' and not n.use_clamp
        return g.mix(source(n.inputs[0]),c1,source(n.inputs[2]),label)
    def blend(a,b,f,label=''):
        return m('ADD',m('MULTIPLY',a,m('SUBTRACT',1.,f)),m('MULTIPLY',b,f),label=label)
    def clip(a,lo,hi):return m('MINIMUM',m('MAXIMUM',a,lo),hi)
    P=attr('D311_SkinRest').outputs['Vector'];C=next(n for n in t.nodes if n.type=='GROUP').outputs
    qT=ctl(TISSUE,p['complexion']);qM=ctl(POWDER,p['powder']);safe=g.attr(FIELD);dose=m('MULTIPLY',qT,safe,label='Native true mucosa and lip protection')
    cheeks=[n.outputs[0]for n in t.nodes if n.label=='Native malar region, broad not contour'];ears=[n.outputs[0]for n in t.nodes if n.label=='Sparse pinna warmth'];assert len(cheeks)==len(ears)==2
    cheek=m('MAXIMUM',*cheeks);ear=m('MAXIMUM',*ears);nose=find('Nose sebaceous T-zone').outputs[0];fore=find('Forehead tissue').outputs[0];chin=find('Chin tissue').outputs[0]
    up=attr('D311_UpperD').outputs['Fac'];lo=attr('D311_LowerD').outputs['Fac'];along=attr('D311_LinerT').outputs['Fac']
    peri=m('MAXIMUM',find('Soft upper-lid tissue field').outputs[0],m('MULTIPLY',find('Soft lower-lid tissue field').outputs[0],.70))
    # Smooth constituent fields attached to native rest surface: no directional
    # lighting, cast shadows, photo-derived texture, spots, scars or veins.
    broad=g.noise(P,p['broad_scale'],2.,.57,'Coherent broad epidermal domains (metric)')
    mid=g.noise(P,p['mid_scale'],2.,.53,'Soft intermediate skin variation (metric)')
    vascular=m('MAXIMUM',cheek,m('MAXIMUM',m('MULTIPLY',nose,.85),m('MAXIMUM',m('MULTIPLY',ear,.75),m('MAXIMUM',m('MULTIPLY',chin,.40),m('MULTIPLY',peri,.32)))))
    perf=m('MULTIPLY',vascular,m('MULTIPLY',p['perfusion_strength'],m('ADD',.60,m('MULTIPLY',mid,.40))),label='Visible regional perfusion, not contour shadow')
    oldbody=find('Thin pink periocular tissue').outputs[0]
    tint=v('MULTIPLY',oldbody,p['perfusion_rgb'],label='Bounded relative warm tissue constituent')
    tissue=g.mix(perf,oldbody,tint,'Regional diffuse complexion (not cosmetic)')
    delta=m('ADD',m('ADD',m('MULTIPLY',m('SUBTRACT',broad,.5),p['broad_gain']),m('MULTIPLY',m('SUBTRACT',mid,.5),p['mid_gain'])),m('SUBTRACT',m('MULTIPLY',fore,.035),m('MULTIPLY',chin,.02)))
    ch=g.N('ShaderNodeCombineXYZ','Spectrally smooth epidermal variability')
    for k,a in zip('XYZ',(.65,.85,1.)):g.I(ch,{k:m('ADD',1.,m('MULTIPLY',delta,a))})
    tissue=v('MULTIPLY',tissue,ch.outputs['Vector'],label='Low/mid-frequency natural skin color')
    body=g.mix(dose,oldbody,tissue,'Independent living complexion; zero prior body')
    # Reconstruct the *unchanged* prior cosmetics over the new substrate.
    verm=find('Actual vermilion role + feathered border');crease=find('Native closed crease tissue (not black outline)');blush=find('Soft malar rose, no contour');lid=find('M2: soft rose-warm eyelid pigment');liner=find('Restrained upper-lash edge, no inner aperture mask')
    raw=mixlike(crease,mixlike(verm,body,'Prior exact vermilion carrier'),'Prior exact crease carrier')
    oldblush=mixlike(blush,raw,'Prior blush on complexion');oldlid=mixlike(lid,oldblush,'Prior orbital pigment on complexion')
    ab=mixlike(find('Porous cosmetic cheek film, not contour'),raw,'Prior optional cheek powder on complexion')
    al=mixlike(find('Soft lower orbital cosmetic pigment'),ab,'Prior optional lower powder');au=mixlike(find('Warm upper orbital cosmetic pigment'),al,'Prior optional upper powder')
    oldfilm=find('0 = original cosmetic stack');qfilm=source(oldfilm.inputs[0]);priorblush=g.mix(qfilm,oldblush,ab,'Inherited cheek stack retained');priorlid=g.mix(qfilm,oldlid,au,'Inherited orbital stack retained')
    # New intentional cosmetics only on true native external eyelid gradients.
    # No extra liner, no aperture pigment, no body shadow painted on skin.
    u=S(up,.0002,p['upper_width_m'],1.,0.,'Soft broad external upper powder feather')
    c=S(up,.0004,p['core_width_m'],1.,0.,'Upper accent soft fade')
    outer=m('ADD',.42,m('MULTIPLY',clip(along,0.,1.),.58),label='Native outer-orbital gradient, no new wing')
    c=m('MULTIPLY',c,outer)
    l=S(lo,.0003,p['lower_width_m'],1.,0.,'Smaller external lower powder feather');l=m('MULTIPLY',l,m('SUBTRACT',1.,m('MULTIPLY',u,.75)))
    master=m('MULTIPLY',C['makeup'],C['shadow']);upper=m('MULTIPLY',master,m('MULTIPLY',u,p['upper_cover']));core=m('MULTIPLY',master,m('MULTIPLY',c,p['core_cover']));lower=m('MULTIPLY',master,m('MULTIPLY',l,p['lower_cover']))
    cosmetic=g.mix(lower,priorblush,p['lower_rgb'],'Intentional subtle lower rose powder');cosmetic=g.mix(upper,cosmetic,p['upper_rgb'],'Intentional broad upper warm taupe transition');cosmetic=g.mix(core,cosmetic,p['core_rgb'],'Intentional concentrated outer upper rose-taupe powder')
    lidcol=g.mix(qM,priorlid,cosmetic,'0 exact inherited orbital makeup');pig=mixlike(liner,lidcol,'Exact inherited liner over selected orbital powder')
    cover=m('MULTIPLY',qM,m('MAXIMUM',upper,m('MAXIMUM',core,lower)),label='Independent powder coverage (not baked light)')
    # Regional physical response: retained original dielectric with modest
    # smoother sebaceous T-zone, dry malar area, shallow dermal scatter.
    tzone=m('MAXIMUM',nose,m('MULTIPLY',fore,.55))
    oldpore=find('Rounded pore depressions, not speckled albedo').outputs[0];population=find('Irregular pore population').outputs[0]
    pores=m('MULTIPLY',m('MULTIPLY',oldpore,population),-1.,label='Native follicular depressions (normal only)')
    pore_region=m('MAXIMUM',nose,m('MAXIMUM',m('MULTIPLY',fore,.42),m('MULTIPLY',cheek,.30)))
    old=find('Skin dielectric + shallow regional SSS');alt=[n for n in t.nodes if n.type=='BSDF_PRINCIPLED' and n!=old];assert len(alt)==1;alt=alt[0]
    go=next(n for n in t.nodes if n.type=='GROUP_OUTPUT');oldmix=go.inputs['BSDF'].links[0].from_node;assert oldmix.type=='MIX_SHADER' and oldmix.inputs[1].links[0].from_node==old and oldmix.inputs[2].links[0].from_node==alt
    oldactive=source(oldmix.inputs[0]);oldpig=source(go.inputs['Pigment']);oldrough=source(go.inputs['Roughness']);oldmask=source(go.inputs['Makeup mask'])
    newBS=[];roughs=[]
    for src,label in ((old,'Living complexion and intentional powder'),(alt,'Living complexion with inherited optional microstructure')):
        bs=H._clone_principled(g,src,label);rough0=source(src.inputs['Roughness']);sss0=source(src.inputs['Subsurface Weight']);spec0=source(src.inputs['Specular IOR Level']);normal0=source(src.inputs['Normal'])
        dr=m('MULTIPLY',dose,m('SUBTRACT',m('MULTIPLY',cheek,p['cheek_rough_add']),m('MULTIPLY',tzone,p['tzone_rough_drop'])))
        rough=clip(m('ADD',rough0,dr),.30,.76);rough=blend(rough,p['powder_rough'],cover,'Matte cosmetic powder physical response')
        ds=m('MULTIPLY',dose,m('SUBTRACT',m('MULTIPLY',tzone,p['tzone_spec_add']),m('MULTIPLY',cheek,p['cheek_spec_drop'])))
        spec=clip(m('ADD',spec0,ds),.27,.55);sss=clip(m('ADD',sss0,m('MULTIPLY',dose,m('MULTIPLY',vascular,p['sss_gain']))),0.,.18)
        bump=g.N('ShaderNodeBump','Region-specific native metric follicular normal')
        g.I(bump,{'Height':pores,'Normal':normal0,'Distance':p['pore_distance_m'],'Strength':m('MULTIPLY',dose,m('MULTIPLY',C['micro'],m('MULTIPLY',pore_region,p['pore_strength'])))})
        for key,a in [('Base Color',pig),('Roughness',rough),('Specular IOR Level',spec),('Subsurface Weight',sss),('Normal',bump.outputs['Normal'])]:_replace(t,bs.inputs[key],a)
        newBS.append(bs.outputs[0]);roughs.append(rough)
    variant=H._mix_shader(g,oldactive,*newBS,'Preserve inherited D46 optional surface state')
    act=m('GREATER_THAN',m('MAXIMUM',qT,m('MULTIPLY',qM,C['makeup'])),0.,label='Both new controls zero: exact inherited closure')
    result=H._mix_shader(g,act,oldmix.outputs[0],variant,'Exact accepted skin rollback')
    _replace(t,go.inputs['BSDF'],result);_replace(t,go.inputs['Pigment'],g.mix(act,oldpig,pig,'Actual selected complexion and powder'));_replace(t,go.inputs['Roughness'],blend(oldrough,blend(*roughs,oldactive),act));_replace(t,go.inputs['Makeup mask'],m('MAXIMUM',oldmask,cover))
    g.layout(go)
    return {'controls':[TISSUE,POWDER],'physical':'same original dielectric IOR/SSS metric scale and radii; bounded local rough/spec/SSS weight, native pore normal; no baked image or light direction','pigment':'relative generic epidermis/perfusion + intentional native upper/lower cosmetic powder; old liner exact','rollback':'actual old D46 closure at both controls0'}

def apply_surface(scene,prefix='D48',config=None,parent_map=None):
    assert prefix=='D48' and scene.name.startswith('35 |');p=_cfg(config);bpy.context.window.scene=scene;bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study'];bpy.context.view_layer.update()
    oldctrl=bpy.data.node_groups[OLDCTRL];ctrl=H._copy_group(oldctrl,prefix+' | Makeup and tissue controls')
    groups={r:H._copy_group(bpy.data.node_groups[n],NEWGROUP[r],ctrl,oldctrl)for r,n in OLDGROUP.items()};info=_modify(groups['skin'],p)
    mats={r:H._replace_mat(bpy.data.materials['D46 | layered tissue | '+r],prefix+' | layered tissue | '+r,t)for r,t in groups.items()};roles={}
    for r in H.SKIN_ROLES:
        o=scene.objects.get(prefix+' | '+r)
        if o is None:assert r=='Cranial vault and cervical support';continue
        assert o.type=='MESH' and o.data.users==1 and len(o.users_scene)==1 and o.users_scene[0]==scene
        before=H._old_shape(o);fallback=list(o.data.materials);slots=H.SLOTS if r==FACE else ('skin',)
        assert len(o.material_slots)==len(slots) and all(s.link=='OBJECT' and s.material.name=='D46 | layered tissue | '+k for s,k in zip(o.material_slots,slots))
        roles[r]=_guard(o,p,r==FACE,parent_map)
        for s,k in zip(o.material_slots,slots):s.material=mats[k]
        assert list(o.data.materials)==fallback and H._old_shape(o)==before
    return {'config':p,'roles':roles,'closure':info,'shape_changed':False,'fallback':'DATA fallback untouched','eyes_lips_crease':'eye material/geometry untouched; lip/crease exact copied native groups with independent inherited Makeup controls'}

def set_surface(complexion,powder,makeup=None):
    assert 0<=complexion<=1 and 0<=powder<=1;t=bpy.data.node_groups[NEWGROUP['skin']];t.nodes[TISSUE].outputs[0].default_value=float(complexion);t.nodes[POWDER].outputs[0].default_value=float(powder)
    if makeup is not None:
        assert 0<=makeup<=1;bpy.data.node_groups['D48 | Makeup and tissue controls'].nodes[H.MAKEUP].outputs[0].default_value=float(makeup)
