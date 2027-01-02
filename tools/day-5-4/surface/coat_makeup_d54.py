"""Native region-bound cosmetic preset with literal prior closure rollback.
No photographs, camera vectors, geometry edits or external maps. Palette is an
art-directed sRGB pigment hypothesis supplied separately, converted to linear
shader data. Existing skin/eye/lip geometry, pigment substrate, M1 state,
normals, bump and old controls are preserved. New master is independent.
"""
from __future__ import annotations
import sys, numpy as np, bpy
from pathlib import Path
for parent in Path(__file__).resolve().parents:
    for b in (parent/'repo/tools',parent):
        q=b/'day-4-2/surface';m=b/'day-3-3/surface'
        if (q/'surface_transport_d42.py').is_file() and (m/'surface_d33_m2.py').is_file():
            sys.path[:0]=[str(q),str(m)];break
    else:continue
    break
else:raise RuntimeError('Missing generic Surface helpers')
import surface_transport_d42 as Q
import surface_d33_m2 as M
ROLE='FaceFit and folded lid margins'
REST='D311_SkinRest';LIP='D311_LipD'
UD='D54_UpperExteriorD';LD='D54_LowerExteriorD';ARC='D54_LidArc';SAFE='D54_ExteriorSkinFace';LU='D54_LipUpperBlend'
FIELDS=(UD,LD,ARC,SAFE,LU)
CONTROL='D54 | Coat look • independent cosmetic controls'
CTRLS=('01 Coat look / 0 = prior appearance','02 Orbital makeup','03 Lip makeup')
SKIN='D54 | Coat look • face only orbital cosmetics'
VERM='D54 | Coat look • native vermilion'
ALT_SKIN='D54 | Coat look • tissue response'
ALT_LIP='D54 | Coat look • lip response'
ALT_M1='D54 | Coat look • optional inherited moist epithelium'
CHART='D54 | Orbital powder placement'
LIPCHART='D54 | Lipstick placement'
def config(p):
    p=dict(p)
    limits={'amount':(0,1),'eye_amount':(0,1),'lip_amount':(0,1),'max_coverage':(.5,.98),
         'mobile_width_m':(.004,.01),'crease_start_m':(.001,.004),'crease_peak_m':(.002,.006),'crease_fade_m':(.006,.013),
         'lower_width_m':(.0015,.0045),'liner_width_m':(.0009,.0025),'inner_width_m':(.0015,.0045),
         'lip_outer_fade_m':(.001,.004),'lip_split_m':(.001,.005),
         'mobile_opacity':(.2,.85),'crease_opacity':(.15,.8),'outer_opacity':(.2,.85),
         'liner_opacity':(.2,.9),'lower_opacity':(.08,.5),'inner_opacity':(.05,.5),
         'lip_opacity':(.2,.95),'powder_roughness':(.42,.80),'inner_roughness':(.32,.65),'lip_roughness':(.38,.70)}
    names=('mobile','crease','outer','liner','lower','inner','lip_upper','lip_lower')
    assert set(p)==set(limits)|{k+'_srgb' for k in names}
    for k,(lo,hi) in limits.items():p[k]=float(p[k]);assert np.isfinite(p[k])and lo<=p[k]<=hi,k
    for k in names:
        q=np.asarray(p[k+'_srgb'],float);assert q.shape==(3,) and np.isfinite(q).all()and np.all((q>=.02)&(q<=.96)),k
        p[k+'_srgb']=q.tolist()
    assert p['crease_start_m']<p['crease_peak_m']<p['crease_fade_m']
    return p
def _srgb(c):
    return tuple(float(x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4) for x in c)
def _smooth(a,b,x):
    z=np.clip((x-a)/(b-a),0.,1.);return z*z*(3-2*z)
def fields(o,c):
    m=o.data;N=len(m.vertices);R=Q.attr(m.attributes[REST]).astype(float);lip=Q.attr(m.attributes[LIP])
    assert R.shape==(N,3) and lip.shape==(N,)
    roles=[{int(v)for p in m.polygons if p.material_index==k for v in p.vertices}for k in range(3)]
    assert len(roles[1])>20 and len(roles[2])>4
    groups={g.name:{v.index for v in m.vertices if any(w.group==g.index and w.weight>.1 for w in v.groups)}
            for g in o.vertex_groups if g.name.startswith('E24 ')}
    data=[];prot=set()
    for side in ('R','L'):
        f=lambda name:groups[f'E24 {side} | {name}']
        rim,ex,canthi,up1,up2,lo1,lo2,contact=[f(n)for n in ('rim','first_exterior','canthi','upper_ring1','upper_ring2','lower_ring1','lower_ring2','contact_ring2')]
        p=rim|canthi|up1|up2|lo1|lo2|contact
        assert not(p&ex) and len(canthi)==2 and len(ex)>=30;prot|=p
        rr=np.array(sorted(rim));ee=np.array(sorted(ex))
        nearest=rr[np.argmin(np.linalg.norm(R[ee,None,:]-R[rr][None,:,:],axis=2),axis=1)]
        u=np.array(sorted(up1));l=np.array(sorted(lo1))
        upper_near=np.min(np.linalg.norm(R[nearest,None,:]-R[u][None,:,:],axis=2),axis=1)
        lower_near=np.min(np.linalg.norm(R[nearest,None,:]-R[l][None,:,:],axis=2),axis=1)
        ok=~np.isin(nearest,list(canthi))
        upper=set(ee[ok&(upper_near<lower_near)].tolist());lower=set(ee[ok&(upper_near>=lower_near)].tolist())
        assert len(upper)>15 and len(lower)>15 and not(upper&lower)
        x=np.abs(R[sorted(canthi),0]);assert x.max()-x.min()>.01
        data.append((side,upper,lower,float(x.min()),float(x.max())))
    U=np.full(N,.05);L=U.copy();T=np.zeros(N);adj=M._edges(m,R)
    stats={}
    for side,up,lo,inner,outer in data:
        same=(R[:,0]<0)if side=='R'else(R[:,0]>=0)
        region=roles[0]&set(np.flatnonzero(same))
        u=M._distance(adj,{i:0. for i in up},forbid=prot|lo,restrict=region,limit=.05)
        l=M._distance(adj,{i:0. for i in lo},forbid=prot|up,restrict=region,limit=.05)
        T[same]=(np.abs(R[same,0])-inner)/(outer-inner)
        U[same]=u[same];L[same]=l[same]
        stats[side]={'upper_seeds':len(up),'lower_seeds':len(lo),'upper_near':int(np.count_nonzero(u<c['crease_fade_m'])),'lower_near':int(np.count_nonzero(l<c['lower_width_m']))}
    # Native per-corner authorization, production shader is never active on
    # any actual skin triangle incident to protected contact/rim/canthi.
    safe=np.zeros(len(m.loops),np.float32);forbidden=0;permitted=0
    for p in m.polygons:
        allow=(p.material_index==0 and not any(i in prot for i in p.vertices))
        if allow:safe[np.array(p.loop_indices)]=1.;permitted+=1
        elif p.material_index==0:forbidden+=1
    assert np.all(U[sorted(prot)]==.05) and np.all(L[sorted(prot)]==.05)
    # Native lip upper/lower role uses an expression-independent rest seam.
    inner=roles[1]&roles[2];outer=roles[0]&roles[1];assert inner and outer and not(inner&outer)
    assert np.max(np.abs(lip[sorted(outer)]))<1e-7
    center=float(np.median(R[sorted(inner),2]));upper=_smooth(center-c['lip_split_m'],center+c['lip_split_m'],R[:,2])
    upper[list(set(range(N))-roles[1])]=0.
    stats['scope']={'protected_rim_contact_and_canthi':len(prot),'skin_polygons_permitted':permitted,'skin_polygons_forbidden':forbidden,'lip_outer_exact_zero':len(outer)}
    return {UD:U.astype(np.float32),LD:L.astype(np.float32),ARC:T.astype(np.float32),SAFE:safe,LU:upper.astype(np.float32)},stats
def _group(name,outputs):
    assert bpy.data.node_groups.get(name) is None
    t=bpy.data.node_groups.new(name,'ShaderNodeTree')
    for n,kind in outputs:t.interface.new_socket(name=n,in_out='OUTPUT',socket_type=kind)
    return t,t.nodes.new('NodeGroupOutput')
def _controls(c):
    t,o=_group(CONTROL,[(n,'NodeSocketFloat')for n in ('amount','eye','lip')]);g=M.G(t)
    for label,key,socket in zip(CTRLS,('amount','eye_amount','lip_amount'),('amount','eye','lip')):
        n=g.N('ShaderNodeValue',label);n.name=label;n.outputs[0].default_value=c[key];t.links.new(n.outputs[0],o.inputs[socket])
    g.layout(o);return t
def _makeup_control():
    t=bpy.data.node_groups.get('D48 | Makeup and tissue controls');assert t and t.nodes.get('00 Makeup master / 0 = base tissue')
    return t
def _chart_controls(g,master,socket):
    n=g.N('ShaderNodeGroup','One independent coat makeup master');n.node_tree=master
    prior=g.N('ShaderNodeGroup','Respect inherited Makeup master');prior.node_tree=_makeup_control()
    return g.m('MULTIPLY',n.outputs['amount'],g.m('MULTIPLY',n.outputs[socket],prior.outputs['makeup']))
def _orbit_chart(c,master):
    t,o=_group(CHART,[(n,k)for n,k in [('Coverage','NodeSocketFloat'),('Pigment','NodeSocketColor'),('Roughness','NodeSocketFloat')]])
    g=M.G(t);m=g.m;mp=g.map;u,l,arc,safe=(g.attr(k)for k in (UD,LD,ARC,SAFE))
    mul=lambda a,b:m('MULTIPLY',a,b)
    add=lambda a,b:m('ADD',a,b)
    prod=lambda *z:__import__('functools').reduce(mul,z)
    upper=mp(m('SUBTRACT',l,u),-.0013,.0013,0.,1.,'Upper/lower chart ownership')
    lower=m('SUBTRACT',1.,upper)
    around=prod(mp(arc,-.10,.07,0.,1.,'Inner taper'),mp(arc,.97,1.13,1.,0.,'Outer taper'))
    up=prod(upper,around);low=prod(lower,mp(arc,.04,.20,0.,1.),mp(arc,.82,1.02,1.,0.))
    mobile=prod(up,mp(u,.0017,c['mobile_width_m'],1.,0.),c['mobile_opacity'])
    crease=prod(up,mp(u,c['crease_start_m'],c['crease_peak_m'],0.,1.),mp(u,c['crease_peak_m'],c['crease_fade_m'],1.,0.),add(.32,mul(.68,mp(arc,.32,.83,0.,1.))),c['crease_opacity'])
    outer=prod(up,mp(u,.0015,c['mobile_width_m'],1.,0.),mp(arc,.47,.82,0.,1.),c['outer_opacity'])
    liner=prod(up,mp(u,.00018,c['liner_width_m'],1.,0.),mp(arc,.08,.28,0.,1.),c['liner_opacity'])
    lower_powder=prod(low,mp(l,.00045,c['lower_width_m'],1.,0.),c['lower_opacity'])
    inner=prod(upper,around,mp(arc,.05,.24,1.,0.),mp(u,.0007,c['inner_width_m'],1.,0.),c['inner_opacity'])
    weights={'mobile':mobile,'crease':crease,'outer':outer,'liner':liner,'lower':lower_powder,'inner':inner}
    total=0.
    for w in weights.values():total=add(total,w)
    # Layered pigment area mixture, independent of viewing or lighting direction.
    denom=m('MAXIMUM',total,1e-6)
    def scale(v,w):
        n=g.N('ShaderNodeVectorMath','Scene-linear pigment weighted contribution');n.operation='SCALE';g.I(n,{'Vector':v,'Scale':w});return n.outputs['Vector']
    V=(0.,0.,0.)
    for name,w in weights.items():V=g.v('ADD',V,scale(_srgb(c[name+'_srgb']),w))
    V=scale(V,m('DIVIDE',1.,denom))
    k=m('DIVIDE',inner,denom);rough=add(mul(c['powder_roughness'],m('SUBTRACT',1.,k)),mul(c['inner_roughness'],k))
    A=prod(m('MINIMUM',total,c['max_coverage']),safe,_chart_controls(g,master,'eye'))
    g.I(o,{'Coverage':A,'Pigment':V,'Roughness':rough});g.layout(o);return t
def _lip_chart(c,master):
    t,o=_group(LIPCHART,[(n,k)for n,k in [('Coverage','NodeSocketFloat'),('Pigment','NodeSocketColor'),('Roughness','NodeSocketFloat')]])
    g=M.G(t);M2=g.m
    outer=g.map(g.attr(LIP),0.,c['lip_outer_fade_m'],0.,1.,'Native external vermilion exact feather')
    cov=M2('MULTIPLY',M2('MULTIPLY',outer,c['lip_opacity']),_chart_controls(g,master,'lip'))
    col=g.mix(g.attr(LU),(*_srgb(c['lip_lower_srgb']),1.),(*_srgb(c['lip_upper_srgb']),1.),'Native lower and upper rose-brick')
    g.I(o,{'Coverage':cov,'Pigment':col,'Roughness':c['lip_roughness']});g.layout(o);return t
def _clone_response(source,name):
    assert bpy.data.node_groups.get(name) is None
    t=source.copy();t.name=name;assert t.name==name
    t.interface.new_socket(name='D54 Pigment',in_out='INPUT',socket_type='NodeSocketColor')
    t.interface.new_socket(name='D54 Cosmetic Roughness',in_out='INPUT',socket_type='NodeSocketFloat')
    g=M.G(t);ing=next(n for n in t.nodes if n.type=='GROUP_INPUT')
    nn=[n for n in t.nodes if n.type=='BSDF_PRINCIPLED'];assert nn
    for n in nn:
        b=n.inputs['Base Color'];r=n.inputs['Roughness'];assert len(b.links)==1 and len(r.links)==1 and n.inputs['Normal'].is_linked
        old=b.links[0].from_socket
        # The pigment film remains layered over 12% actual underlying variation;
        # all original normal, bump, subsurface/metallic/optical settings untouched.
        g.I(n,{'Base Color':g.mix(.88,old,ing.outputs['D54 Pigment'],'Cosmetic pigment over native tissue'),
               'Roughness':ing.outputs['D54 Cosmetic Roughness']})
    return t
def _alt(g,donor,name,chart):
    t=_clone_response(donor.node_tree,name);n=g.N('ShaderNodeGroup','Reversible native cosmetic response');n.node_tree=t
    for p in donor.inputs:
        q=n.inputs[p.name]
        if p.is_linked:g.t.links.new(p.links[0].from_socket,q)
        else:q.default_value=p.default_value
    g.I(n,{'D54 Pigment':chart.outputs['Pigment'],'D54 Cosmetic Roughness':chart.outputs['Roughness']})
    return n.outputs['BSDF']
def _mix(g,w,a,b,label):
    n=g.N('ShaderNodeMixShader',label);g.I(n,{0:w,1:a,2:b});return n.outputs[0]
def _material(prior,name,chart,lip=False):
    assert bpy.data.materials.get(name) is None
    mat=prior.copy();mat.name=name;assert mat.name==name
    t=mat.node_tree;g=M.G(t);out=next(n for n in t.nodes if n.type=='OUTPUT_MATERIAL'and n.is_active_output)
    sink=out.inputs['Surface'];assert len(sink.links)==1;old=sink.links[0].from_socket
    d=g.N('ShaderNodeGroup','Native cosmetic placement');d.node_tree=chart
    if not lip:
        donor=old.node;assert donor.type=='GROUP' and donor.inputs['Vermilion role'].default_value==0.
        alt=_alt(g,donor,ALT_SKIN,d)
    else:
        # Preserve the actual D53 reversible moist/dry branch and its controls,
        # not a synthetic replacement of the selected previous optical graph.
        oldmix=old.node;assert oldmix.type=='MIX_SHADER' and oldmix.inputs[0].is_linked
        a=oldmix.inputs[1].links[0].from_node;b=oldmix.inputs[2].links[0].from_node
        assert a.type==b.type=='GROUP' and a.inputs['Vermilion role'].default_value==b.inputs['Vermilion role'].default_value==1.
        assert t.nodes['D53 | Vermilion epithelium / 0 = inherited optics'].outputs[0].default_value==0.
        alt=_mix(g,oldmix.inputs[0].links[0].from_socket,_alt(g,a,ALT_LIP,d),_alt(g,b,ALT_M1,d),'Preserve exact inherited optional epithelium state')
    final=_mix(g,d.outputs['Coverage'],old,alt,'Literal old closure at makeup zero or outside chart')
    t.links.remove(sink.links[0]);t.links.new(final,sink);g.layout(out);return mat
def set_coat(amount,eye=None,lip=None):
    t=bpy.data.node_groups[CONTROL]
    for n,v in zip(CTRLS,(amount,eye,lip)):
        if v is not None:assert 0<=v<=1;t.nodes[n].outputs[0].default_value=float(v)
def apply_coat_makeup(scene,prefix='D54',config_data=None):
    c=config(config_data);Q.switch(scene);o=scene.objects[prefix+' | '+ROLE]
    assert o.type=='MESH'and o.data.users==1 and len(o.users_scene)==1 and o.users_scene[0]==scene
    assert len(o.material_slots)==3 and all(s.link=='OBJECT' for s in o.material_slots)
    assert o.material_slots[0].material.name.endswith(' | layered tissue | skin') and o.material_slots[1].material.name.startswith('D53 | Layered dry and moist vermilion')
    assert not any(o.data.attributes.get(n) for n in FIELDS)
    old=Q.legacy_graphs();a=Q.signatures(scene,prefix+' | ');F,stats=fields(o,c)
    m=o.data;idx=m.attributes.active_index
    for k,A in F.items():
        n=m.attributes.new(k,'FLOAT','CORNER' if k==SAFE else 'POINT');n.data.foreach_set('value',A);assert np.array_equal(A,Q.attr(n))
    m.attributes.active_index=idx
    control=_controls(c);orb=_orbit_chart(c,control);lip=_lip_chart(c,control)
    o.material_slots[0].material=_material(o.material_slots[0].material,SKIN,orb)
    o.material_slots[1].material=_material(o.material_slots[1].material,VERM,lip,True)
    b=Q.signatures(scene,prefix+' | ');assert set(a)==set(b)
    for k in a:
        if k!=ROLE:assert a[k]==b[k],k
    x,y=a[ROLE],b[ROLE]
    assert all(x[k]==y[k]for k in x if k not in ('attrs','slots'))
    assert set(y['attrs'])==set(x['attrs'])|set(FIELDS) and all(y['attrs'][k]==v for k,v in x['attrs'].items())
    assert x['slots']['mesh']==y['slots']['mesh'] and x['slots']['object'][2]==y['slots']['object'][2]
    now=Q.legacy_graphs();assert all(now[k][n]==v for k in old for n,v in old[k].items())
    return {'field_sha256':{k:Q.bh(A)for k,A in F.items()},'config':c,'chart_stats':stats,'native_scope':{'object_slots':[0,1],'old_mesh_geometry_shape_keys_fields_normals_fallback_and_crease_exact':True,'prior_materials_and_groups_exact':True},'controls':CONTROL,'source_palette_hypothesis':'art-directed display swatches, scene-linear color role; not sampled or calibrated personal pigment'}
