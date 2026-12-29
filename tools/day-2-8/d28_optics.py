"""D28 isolated anterior optics; no mesh edits, file IO, scene copies or source painting."""
import bpy

N_CORNEA=1.376
N_AQUEOUS=1.336
RELATIVE_INTERNAL=N_CORNEA/N_AQUEOUS
PROFILES=('two_interface_aqueous','effective_one_interface')
BOUNDARY_NAMES=('FRONT','BACK','COLLAR')
ROUGHNESS=.045

class Graph:
    def __init__(self,name):
        self.mat=bpy.data.materials.new(name);self.mat.use_nodes=True;self.t=self.mat.node_tree;self.t.nodes.clear()
    def node(self,kind,title,x=0,y=0):
        node=self.t.nodes.new(kind);node.label=title;node.location=(x,y);return node
    def put(self,i,v):
        if isinstance(v,bpy.types.NodeSocket):self.t.links.new(v,i)
        else:i.default_value=v
    def inputs(self,n,pairs):
        for k,v in pairs.items():self.put(n.inputs[k],v)
    def math(self,op,a,b,x=0,y=0):
        n=self.node('ShaderNodeMath',op,x,y);n.operation=op
        self.inputs(n,{0:a,1:b});return n.outputs[0]
    def v(self,op,a,b=None,x=0,y=0):
        n=self.node('ShaderNodeVectorMath',op,x,y);n.operation=op
        self.inputs(n,{0:a,**({1:b} if b is not None else {})})
        return n.outputs['Value' if op=='LENGTH' else 'Vector']
    def map(self,t,a,b,c,d,lab,x=0,y=0):
        n=self.node('ShaderNodeMapRange',lab,x,y);n.interpolation_type='SMOOTHSTEP';n.clamp=True
        self.inputs(n,{'Value':t,'From Min':a,'From Max':b,'To Min':c,'To Max':d})
        return n.outputs['Result']
    def noise(self,p,scale,title,x=0,y=0):
        n=self.node('ShaderNodeTexNoise',title,x,y)
        self.inputs(n,{'Vector':p,'Scale':scale,'Detail':2,'Roughness':.58})
        return n.outputs['Fac']
    def output(self,s):
        out=self.node('ShaderNodeOutputMaterial','Native Cycles surface',240,0)
        self.put(out.inputs['Surface'],s);return self.mat

def window_material(name, ratio, *, roughness=ROUGHNESS, shadow_pass=True):
    """One directed dielectric boundary. Glass closure handles the reverse IOR on BACKFACING.
    IOR is n_material-side / n_normal-side, not an absolute object/world oracle.
    ratio=None is a straight, lossless diagnostic pass-through.
    """
    g=Graph(name)
    straight=g.node('ShaderNodeBsdfTransparent','No extra medium interface',-370,-160)
    if ratio is None:return g.output(straight.outputs[0])
    gl=g.node('ShaderNodeBsdfGlass','Real reflection + Snell transmission',-370,100);gl.distribution='BECKMANN'
    g.inputs(gl,{'Color':(1,1,1,1),'Roughness':roughness,'IOR':ratio})
    s=gl.outputs[0]
    if shadow_pass:
        # Identical for A/B. This deliberately does not simulate eye caustic lighting.
        path=g.node('ShaderNodeLightPath','Existing F2 direct-shadow approximation',-650,270)
        m=g.node('ShaderNodeMixShader','Shadow rays only can bypass; camera paths do not',-80,80)
        g.inputs(m,{0:path.outputs['Is Shadow Ray'],1:s,2:straight.outputs[0]});s=m.outputs[0]
    return g.output(s)

def sclera_material(name):
    g=Graph(name)
    tex=g.node('ShaderNodeTexCoord','Object coordinate in model metres',-760,80)
    f=g.noise(tex.outputs['Object'],360,'Subtle achromatic tissue variation',-570,70)
    t=g.map(f,0,1,.414,.462,'Off-white tissue, no painted wedge',-350,125)
    rough=g.map(f,0,1,.44,.49,'Soft tissue roughness',-350,-130)
    bs=g.node('ShaderNodeBsdfPrincipled','Restrained shallow tissue scattering, not pure white',-80,0)
    g.inputs(bs,{'Base Color':t,'Roughness':rough,'IOR':1.40,'Specular IOR Level':.40,
                 'Subsurface Weight':.061,'Subsurface Scale':.00092,'Subsurface Radius':(1,.70,.54),
                 'Coat Weight':0,'Metallic':0})
    return g.output(bs.outputs[0])

def iris_material(name):
    g=Graph(name)
    uv=g.node('ShaderNodeUVMap','Geometry-authored D28 local pupil centre',-1500,100);uv.uv_map='D28_OPTICAL_UV'
    d=g.v('SUBTRACT',uv.outputs['UV'],(.5,.5,0),-1320,100)
    r=g.math('MULTIPLY',g.v('LENGTH',d,x=-1120,y=-110),32,-940,-110)
    heading=g.v('MULTIPLY',g.v('NORMALIZE',d,x=-1120,y=150),(10,10,0),-940,150)
    ax=g.node('ShaderNodeCombineXYZ','Slow annular variation',-920,-370)
    g.put(ax.inputs['Z'],g.math('MULTIPLY',r,.60,-720,-430))
    noise_uv=g.v('ADD',heading,ax.outputs[0],-720,160)
    fibres=g.noise(noise_uv,1,'Irregular neutral radial tissue, no periodic spokes',-520,165)
    ring=g.noise(d,90,'Sparse achromatic pigment cells',-520,-170)
    amp=g.map(r,5.45,6.9,1,.24,'Taper detail, not limbal darkening',-520,-480)
    color0=g.math('ADD',g.math('MULTIPLY',fibres,.75,-325,330),g.math('MULTIPLY',ring,.25,-325,150),-100,330)
    var=g.math('MULTIPLY',g.math('SUBTRACT',color0,.5,-315,500),
        g.math('MULTIPLY',amp,.077,-315,-340),-100,510)
    base=g.math('ADD',.151,var,-310,690)
    rough=g.map(fibres,0,1,.50,.57,'Diffuse tissue roughness',-300,-140)
    bs=g.node('ShaderNodeBsdfPrincipled','Geometric iris and aperture, not mapped onto shell',0,0)
    g.inputs(bs,{'Base Color':base,'Roughness':rough,'IOR':1.39,'Specular IOR Level':.38,'Coat Weight':0})
    return g.output(bs.outputs[0])

def _get(scene,prefix,role,side):
    ob=scene.objects.get(f'{prefix} | {role} {side}')
    if ob is None or ob.type!='MESH' or ob.hide_render:raise ValueError(f'Missing exact visible {prefix} | {role} {side}')
    return ob

def _inspect_cornea(o):
    m=o.data
    a=m.attributes.get('D28_OpticalBoundary')
    if not a or a.domain!='FACE' or a.data_type!='INT' or len(a.data)!=len(m.polygons):
        raise ValueError(f'FACE/INT boundary contract not found on {o.name}')
    if len(o.material_slots)!=3 or any(p.material_index!=d.value for p,d in zip(m.polygons,a.data,strict=True)) or {d.value for d in a.data}!={0,1,2}:
        raise ValueError(f'Exact material slot mapping FRONT/BACK/COLLAR required on {o.name}')
    incidence={}
    directions={}
    for p in m.polygons:
        vs=tuple(p.vertices)
        for a,b in zip(vs,vs[1:]+vs[:1]):
            k=tuple(sorted((a,b)));incidence[k]=incidence.get(k,0)+1;directions[k]=directions.get(k,0)+(1 if a<b else -1)
    if any(x!=2 for x in incidence.values()) or any(directions.values()):
        raise ValueError(f'Cornea not closed with consistent orientation: {o.name}')

def _restore(rows):
    for o,index,link,original in reversed(rows):
        slot=o.material_slots[index]
        if link=='DATA':
            slot.material=None;slot.link='DATA'
            if slot.material!=original:raise RuntimeError(f'Original mesh slot differs: {o.name}:{index}')
        else:slot.material=original

def apply_eye_optics(scene,prefix='D28',variant='two_interface_aqueous'):
    """Bind new object-only materials to explicitly isolated scene 14. Returns a JSON-safe report."""
    if not scene.name.startswith('14') or variant not in PROFILES:raise ValueError('D28 scene 14 and one explicit optics variant required')
    eyes={}
    for side in ('R','L'):
        cor=_get(scene,prefix,'Corneal shell',side)
        ir=_get(scene,prefix,'Iris diaphragm',side)
        sc=_get(scene,prefix,'Scleral volume',side)
        pupil=_get(scene,prefix,'Pupil baffle',side)
        _inspect_cornea(cor)
        if not ir.data.uv_layers.get('D28_OPTICAL_UV') or len(ir.material_slots)!=1 or len(sc.material_slots)!=1:
            raise ValueError(f'Expected authored iris XY UV and one opaque slot, {side}')
        if any(any(x!=scene for x in o.users_scene) for o in (cor,ir,sc)):
            raise ValueError('Target Object shared with history; isolate Object IDs first')
        eyes[side]=(cor,ir,sc,pupil)
    phys=variant=='two_interface_aqueous'
    ratios=(N_CORNEA,RELATIVE_INTERNAL,None) if phys else (N_AQUEOUS,None,None)
    name=f'{prefix} | {variant}'
    cornea=[window_material(name+' | '+s,q) for s,q in zip(BOUNDARY_NAMES,ratios,strict=True)]
    iris=iris_material(name+' | iris')
    sclera=sclera_material(name+' | sclera')
    rows=[];changed=[]
    try:
        for side,(co,ir,sc,_) in eyes.items():
            for o,index,new in [*( (co,j,m) for j,m in enumerate(cornea)),(ir,0,iris),(sc,0,sclera)]:
                sl=o.material_slots[index]
                rows.append((o,index,sl.link,sl.material))
                sl.link='OBJECT';sl.material=new
                changed.append(dict(object=o.name,slot=index,material=new.name))
    except Exception:
        _restore(rows);raise
    return {'variant':variant,'interfaces':dict(zip(BOUNDARY_NAMES,ratios,strict=True)),
            'changed':changed,'pupils_preserved':[u[-1].name for u in eyes.values()],
            'corneal_roughness_shared':ROUGHNESS,
            'direct_shadow_pass':'same F2 approximation in both profiles; excludes explicit caustic illumination',
            'interpretation':'virtual aqueous region, no duplicate faces or physical volume' if phys else
                'effective exterior n=1.336 with lossless rear pass-through; reduced angular approximation',
            'collar':'transparent diagnostic, must be buried; external first-hit collar exposure rejects validity'}
