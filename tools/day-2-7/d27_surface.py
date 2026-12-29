"""D27 native procedural tissue. No geometry changes, disk IO or external assets."""
from collections import defaultdict
from statistics import median
import bpy

FACE='FaceFit and folded lid margins'
VAULT='Cranial vault and cervical support'
SKIN_SLOTS=('Skin • procedural reflected-color prior','Neutral vermilion • roughness/shine trial',
            'Neutral closed crease • uncoated tissue')
PRESET=dict(warmth=.48, variation=.63, microrelief=.76, roughness=.565, scatter=.065, iris_detail=.72)
DOMAINS=dict(warmth=(0,1),variation=(0,1),microrelief=(0,1),roughness=(.47,.68),scatter=(0,.12),iris_detail=(0,1))

def put(tree, target, val):
    if isinstance(val,bpy.types.NodeSocket): tree.links.new(val,target)
    else: target.default_value=val

class Graph:
    def __init__(self,t):self.t=t
    def node(self,kind,label=None):
        n=self.t.nodes.new(kind)
        if label:n.label=label
        return n
    def inputs(self,n,props):
        for k,v in props.items():put(self.t,n.inputs[k],v)
    def math(self,op,a,b=None):
        n=self.node('ShaderNodeMath');n.operation=op
        self.inputs(n,{0:a,**({1:b} if b is not None else {})})
        return n.outputs[0]
    def vector(self,op,a,b=None):
        n=self.node('ShaderNodeVectorMath');n.operation=op
        self.inputs(n,{0:a,**({1:b} if b is not None else {})})
        return n.outputs['Value' if op in ('LENGTH','DISTANCE','DOT_PRODUCT') else 'Vector']
    def map(self,x,a,b,c,d,label):
        n=self.node('ShaderNodeMapRange',label); n.interpolation_type='SMOOTHSTEP';n.clamp=True
        self.inputs(n,{'Value':x,'From Min':a,'From Max':b,'To Min':c,'To Max':d})
        return n.outputs[0]
    def mix(self,f,a,b,label):
        n=self.node('ShaderNodeMixRGB',label);self.inputs(n,{0:f,1:a,2:b});return n.outputs[0]
    def noise(self,p,scale,detail,rough,label):
        n=self.node('ShaderNodeTexNoise',label)
        self.inputs(n,{'Vector':p,'Scale':scale,'Detail':detail,'Roughness':rough})
        return n.outputs['Fac']
    def ellipse(self,p,center,radii,label,inner=.2,outer=1.0):
        v=self.vector('DIVIDE',self.vector('SUBTRACT',p,center),radii)
        return self.map(self.vector('LENGTH',v),inner,outer,1,0,label)
    def layout(self,out):
        depths={}
        def visit(n,d):
            if depths.get(n,-1)>=d:return
            depths[n]=d
            for inp in n.inputs:
                for l in inp.links:visit(l.from_node,d+1)
        visit(out,0)
        rows=defaultdict(int)
        for n in self.t.nodes:
            d=depths.get(n,0);n.location=(-222*d,-177*rows[d]);rows[d]+=1

def create_skin_group(prefix,settings):
    tree=bpy.data.node_groups.new(prefix+' | continuous tissue field','ShaderNodeTree')
    io=tree.interface
    for label,key in (('Warmth','warmth'),('Tonal variation','variation'),('Micro relief','microrelief'),
                      ('Matte roughness','roughness'),('SSS weight','scatter')):
        s=io.new_socket(name=label,in_out='INPUT',socket_type='NodeSocketFloat')
        s.min_value,s.max_value=DOMAINS[key];s.default_value=settings[key]
    for name in ('Vermilion role','Crease role'):
        s=io.new_socket(name=name,in_out='INPUT',socket_type='NodeSocketFloat')
        s.min_value=0;s.max_value=1;s.default_value=0
    for name,kind in (('BSDF','NodeSocketShader'),('Diffuse albedo','NodeSocketColor'),('Roughness field','NodeSocketFloat')):
        io.new_socket(name=name,in_out='OUTPUT',socket_type=kind)
    g=Graph(tree);m=g.math;v=g.vector;e=g.ellipse
    x=g.node('NodeGroupInput').outputs;out=g.node('NodeGroupOutput')
    p=g.node('ShaderNodeTexCoord','Object metres | shared face/vault datum').outputs['Object']
    lip=e(p,(.001,-.0525,-.0432),(.026,.016,.0096),'Soft vermilion envelope',.22)
    oral=e(p,(.001,-.0500,-.0433),(.024,.015,.0048),'Anatomical closed crease',.25)
    eye=m('MAXIMUM',*[e(p,(cx,-.039,.030),(.017,.018,.012),'Soft periorbital tissue zone',.13,1.07) for cx in (-.033,.032)])
    cheek=m('MAXIMUM',*[e(p,(cx,-.042,-.012),(.033,.027,.029),'Faint malar warmth',.20,1.16) for cx in (-.046,.044)])
    t=m('MAXIMUM',e(p,(0,-.059,.0035),(.022,.023,.027),'Nose T-zone'),
                     e(p,(0,-.044,.050),(.043,.030,.034),'Forehead T-zone'))
    base=g.mix(x['Warmth'],(.394,.251,.206,1),(.429,.254,.194,1),'Generic neutral warm tissue (not calibration)')
    zone=m('MULTIPLY',m('MAXIMUM',m('MULTIPLY',eye,.19),m('MULTIPLY',cheek,.22)),x['Tonal variation'])
    flesh=g.mix(zone,base,(.437,.229,.179,1),'Sparse diffuse zonation; no shadows')
    meso=g.noise(p,118,2,.51,'Faint ~8.5 mm tonal breakup')
    mult=m('ADD',1,m('MULTIPLY',m('SUBTRACT',meso,.5),m('MULTIPLY',x['Tonal variation'],.095)))
    flesh=v('MULTIPLY',flesh,mult) # float→vector broadcast in Blender
    lip_w=m('MULTIPLY',lip,m('ADD',.28,m('MULTIPLY',x['Vermilion role'],.50)))
    # V2: only the existing vermilion slot changes pigment. Keep V1 roughness,
    # bump, SSS, crease and facial/crown albedo graph exactly as they were.
    vermilion_only=m('SUBTRACT',x['Vermilion role'],x['Crease role'])
    z=g.node('ShaderNodeSeparateXYZ','Model-coordinate upper/lower distinction')
    g.inputs(z,{'Vector':p})
    upper=g.map(z.outputs['Z'],-.0448,-.0418,0,1,'Gentle vermilion tissue separation')
    new_tint=g.mix(upper,(.355,.132,.115,1),(.337,.111,.103,1),'Subtle lower/upper neutral red')
    tint=g.mix(vermilion_only,(.330,.130,.109,1),new_tint,'Only the existing vermilion slot')
    tighter=g.map(lip,.15,.73,0,1,'Soft slot interior emphasis, no contour')
    paint_delta=m('SUBTRACT',m('MULTIPLY',tighter,.59),m('MULTIPLY',lip,.50))
    pigment=m('ADD',lip_w,m('MULTIPLY',vermilion_only,paint_delta))
    flesh=g.mix(pigment,flesh,tint,'Bounded vermilion pigment V2, no new border')
    crease_w=m('MULTIPLY',oral,m('MULTIPLY',x['Crease role'],.46))
    albedo=g.mix(crease_w,flesh,(.235,.082,.072,1),'Subtle tissue in existing crease')
    rr=g.noise(p,700,2,.58,'Micro roughness ~1.4 mm')
    rough=m('ADD',x['Matte roughness'],m('MULTIPLY',m('SUBTRACT',rr,.5),.085))
    rough=m('SUBTRACT',rough,m('ADD',m('MULTIPLY',eye,.041),m('MULTIPLY',t,.050)))
    rough=m('SUBTRACT',rough,m('MULTIPLY',lip_w,.10))
    rough=m('ADD',rough,m('MULTIPLY',crease_w,.10))
    rough=m('MINIMUM',m('MAXIMUM',rough,.40),.69)
    pores=g.noise(p,3650,2,.56,'Micropores ~0.27 mm; bump, not displacement')
    lines=g.noise(v('MULTIPLY',p,(1720,215,330)),1,2,.53,'Faint lip crease anisotropy')
    height=m('ADD',m('MULTIPLY',pores,m('SUBTRACT',1,lip_w)),m('MULTIPLY',lines,lip_w))
    bw=m('MULTIPLY',x['Micro relief'],m('SUBTRACT',.22,m('MULTIPLY',eye,.155)))
    bump=g.node('ShaderNodeBump','Normal perturbation only | 20 µm distance')
    g.inputs(bump,{'Height':height,'Strength':bw,'Distance':.000020})
    bs=g.node('ShaderNodeBsdfPrincipled','Matte tissue and shallow diffusion')
    g.inputs(bs,{'Base Color':albedo,'Roughness':rough,'Normal':bump.outputs['Normal'],
                 'IOR':1.43,'Specular IOR Level':.40,'Subsurface Weight':x['SSS weight'],
                 'Subsurface Radius':(1,.46,.30),'Subsurface Scale':.0008,'Coat Weight':0,'Metallic':0})
    g.inputs(out,{'BSDF':bs.outputs[0],'Diffuse albedo':albedo,'Roughness field':rough});g.layout(out)
    return tree

def finish(g,out,socket,diagnostic):
    if diagnostic:
        em=g.node('ShaderNodeEmission',diagnostic+' only | diagnostic')
        g.inputs(em,{'Color':socket});socket=em.outputs[0]
    g.inputs(out,{'Surface':socket});g.layout(out)

def skin_material(prefix,tree,role,diagnostic):
    mat=bpy.data.materials.new(f'{prefix} | tissue | {role}'+(' | '+diagnostic if diagnostic else ''))
    mat.use_nodes=True;mat.node_tree.nodes.clear();g=Graph(mat.node_tree)
    o=g.node('ShaderNodeOutputMaterial')
    n=g.node('ShaderNodeGroup','D27 LIVE | shared continuous tissue controls');n.node_tree=tree
    g.inputs(n,{'Vermilion role':float(role in ('vermilion','crease')),'Crease role':float(role=='crease')})
    finish(g,o,n.outputs[{None:'BSDF','albedo':'Diffuse albedo','roughness':'Roughness field'}[diagnostic]],diagnostic)
    return mat

def iris_uv_contract(obj,axis):
    uv=obj.data.uv_layers.get('EYE_OPTIC_XZ')
    if not uv or len(uv.data)!=len(obj.data.loops):raise ValueError(f'Missing optic UV: {obj.name}')
    xs,zs=[],[]
    for l,d in zip(obj.data.loops,uv.data,strict=True):
        p=obj.matrix_world@obj.data.vertices[l.vertex_index].co
        u,v=d.uv;xs.append(p.x-.032*u);zs.append(p.z-.032*v)
    x0,z0=median(xs),median(zs)
    if max(max(abs(i-x0) for i in xs),max(abs(i-z0) for i in zs))>.00010:
        raise ValueError(f'F2 UV does not match metric XZ chart: {obj.name}')
    # The authored axis is a control Empty in a render-excluded collection.
    # Its cached matrix_world may be zero on first scene selection.
    if len(axis.constraints):raise ValueError(f'Unresolved constrained optical datum: {axis.name}')
    matrix=(axis.parent.matrix_world@axis.matrix_parent_inverse@axis.matrix_basis
            if axis.parent else axis.matrix_basis)
    p=matrix.translation
    u,v=(p.x-x0)/.032,(p.z-z0)/.032
    if any(not .25<f<.75 for f in (u,v)):raise ValueError(f'Authored iris axis invalid: {obj.name}')
    return u,v

def iris_material(prefix,side,center,detail,diagnostic):
    mat=bpy.data.materials.new(f'{prefix} | neutral iris | {side}'+(' | '+diagnostic if diagnostic else ''))
    mat.use_nodes=True;mat.node_tree.nodes.clear();g=Graph(mat.node_tree);m=g.math;v=g.vector
    o=g.node('ShaderNodeOutputMaterial')
    uv=g.node('ShaderNodeUVMap','Inherited F2 chart, sampled at authored axis');uv.uv_map='EYE_OPTIC_XZ'
    d=v('SUBTRACT',uv.outputs['UV'],(*center,0))
    radius=m('MULTIPLY',v('LENGTH',d),32)
    direction=v('MULTIPLY',v('NORMALIZE',d),(12,12,0))
    r=g.node('ShaderNodeCombineXYZ');g.inputs(r,{'Z':m('MULTIPLY',radius,.55)})
    s=v('ADD',direction,r.outputs[0])
    fibres=g.noise(s,1,2,.60,'Irregular radial microstroma, no evenly spaced spokes')
    fine=g.noise(d,75,2,.54,'Sparse neutral iris variation')
    ti=g.map(radius,2.55,3.20,.40,1,'Soft inner taper')
    to=g.map(radius,5.60,6.55,1,.22,'No dark limbal outline')
    amp=m('MULTIPLY',m('MULTIPLY',ti,to),.032*detail)
    mod=m('MULTIPLY',m('SUBTRACT',m('ADD',m('MULTIPLY',fibres,.75),m('MULTIPLY',fine,.25)),.50),amp)
    gray=m('ADD',.148,mod)
    rough=m('ADD',.52,m('MULTIPLY',m('SUBTRACT',fibres,.5),.063*detail))
    bs=g.node('ShaderNodeBsdfPrincipled','Iris diaphragm; actual sclera/cornea/pupil unchanged')
    g.inputs(bs,{'Base Color':gray,'Roughness':rough,'IOR':1.39,'Specular IOR Level':.42,'Coat Weight':0})
    finish(g,o,{None:bs.outputs[0],'albedo':gray,'roughness':rough}[diagnostic],diagnostic)
    return mat

def _get(scene,prefix,suffix):
    n=scene.objects.get(prefix+' | '+suffix)
    if n is None:raise ValueError(f'Missing exact object {prefix} | {suffix}')
    return n

def _matches(slot,name):
    return slot.name==name or slot.name.startswith(name+'.')

def restore_surface(changes):
    for o,i,link,material in reversed(changes):
        slot=o.material_slots[i]
        if link=='DATA':
            slot.material=None;slot.link='DATA'
            if slot.material!=material:raise RuntimeError(f'Original DATA material changed: {o.name}:{i}')
        else:slot.material=material

def apply_surface(scene,prefix='D27',*,skin=True,optic=False,source_prefix='D26',
                  settings=None,diagnostic=None,allow_shared_probe=False):
    """Returns rollback list. Only actual editable scene 13 unless throwaway probe."""
    if diagnostic not in (None,'albedo','roughness'):raise ValueError(diagnostic)
    params=PRESET | (settings or {})
    for key,(lo,hi) in DOMAINS.items():
        if not lo<=float(params[key])<=hi:raise ValueError(f'Invalid control {key}')
    if not allow_shared_probe and not scene.name.startswith('13'):
        raise ValueError('Apply only to editable scene 13, not historical sources')
    targets=[]
    if skin:
        face=_get(scene,source_prefix,FACE); vault=_get(scene,source_prefix,VAULT)
        if max(abs(face.matrix_world[r][c]-vault.matrix_world[r][c]) for r in range(4) for c in range(4))>1.e-7:
            raise ValueError('Face/vault need equal object transforms for continuous shared field')
        if tuple(s.name for s in face.material_slots)!=SKIN_SLOTS or tuple(s.name for s in vault.material_slots)!=(SKIN_SLOTS[0],):
            raise ValueError('Unexpected historical face/vault slots; use clean Object duplicates')
        targets.extend((face,vault))
    if optic:
        eyes={}
        for side in ('R','L'):
            iris=_get(scene,source_prefix,'Iris diaphragm '+side)
            axis=_get(scene,source_prefix,'Optical axis '+side)
            cornea=_get(scene,source_prefix,'Corneal shell '+side)
            sclera=_get(scene,source_prefix,'Scleral volume '+side)
            pupil=_get(scene,source_prefix,'Pupil baffle '+side)
            for o,part in ((iris,'iris'),(cornea,'cornea'),(sclera,'sclera'),(pupil,'pupil')):
                if len(o.material_slots)!=1 or not _matches(o.material_slots[0],f'D25 | optical | {part}'):
                    raise ValueError(f'Baseline F2 optical material slot mismatch: {o.name}')
            eyes[side]=(iris,iris_uv_contract(iris,axis));targets.append(iris)
    if not allow_shared_probe and any(any(s!=scene for s in o.users_scene) for o in targets):
        raise ValueError('Target Object ID shared across scenes; duplicate Object IDs first (Mesh IDs may be shared).')
    rows=[]
    if skin:
        tree=create_skin_group(prefix,params)
        mats={role:skin_material(prefix,tree,role,diagnostic) for role in ('skin','vermilion','crease')}
        rows.extend((face,k,mats[role]) for k,role in enumerate(('skin','vermilion','crease')))
        rows.append((vault,0,mats['skin']))
    if optic:
        for side,(iris,center) in eyes.items():rows.append((iris,0,iris_material(prefix,side,center,params['iris_detail'],diagnostic)))
    changes=[]
    try:
        for o,i,mat in rows:
            slot=o.material_slots[i];changes.append((o,i,slot.link,slot.material))
            slot.link='OBJECT';slot.material=mat
    except Exception:
        restore_surface(changes);raise
    return changes
