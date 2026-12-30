"""D29 neutral scleral transport probe; object-only rebinding, never geometry/light or scene save.

Hypothesis: short-range subsurface collagen scatter softens deep inner scleral self-shadow.
One controlled variable: Principled Subsurface Weight .061 -> .30. Same IOR, base, radius,
scale (.92 mm), roughness, metallic/transmission and all pupil/iris/cornea inputs.
No anatomy calibration, painted shadow, or claimed physiological specimen parameters.
"""
import bpy
from math import isclose

OLD_WEIGHT=.061
PROBE_WEIGHT=.30
VARIANTS=('inherited_I','collagen_transport')
SOURCE_NAME='D28 | two_interface_aqueous | sclera'

def socket(node,name):
    # Blender 4.x may hide legacy Principled inputs from name lookup while
    # retaining their native socket and value. Verify them by iteration.
    found=[q for q in node.inputs if q.name==name]
    if len(found)!=1:raise ValueError(f'Expected input {name}')
    return found[0]

def source_shader(material):
    if not material or not material.use_nodes or not material.node_tree:
        raise ValueError('Expected inherited sclera node graph')
    nodes=[n for n in material.node_tree.nodes if n.type=='BSDF_PRINCIPLED']
    if len(nodes)!=1:raise ValueError('Scleral transport contract must use one Principled BSDF')
    n=nodes[0]
    numeric={'Subsurface Weight':OLD_WEIGHT,'Subsurface Scale':.00092,'IOR':1.4,
             'Subsurface IOR':1.4,'Metallic':0.,'Transmission Weight':0.,'Coat Weight':0.,
             'Emission Strength':0.}
    if n.subsurface_method!='RANDOM_WALK' or any(
           socket(n,key).is_linked or not isclose(socket(n,key).default_value,val,rel_tol=1e-5,abs_tol=1e-8)
           for key,val in numeric.items()):
        raise ValueError('Inherited I sclera scattering/reflectance values differ')
    if tuple(round(v,5) for v in socket(n,'Subsurface Radius').default_value)!=(1.,.7,.54):
        raise ValueError('I sclera radius differs')
    for key in ('Base Color','Roughness'):
        if not socket(n,key).is_linked:raise ValueError('I sclera procedural fields absent')
    return n

def geometry_guard(obj):
    if obj is None or obj.type!='MESH':raise ValueError('Missing expected mesh object')
    edges={}
    dirs={}
    for poly in obj.data.polygons:
        vs=tuple(poly.vertices)
        for a,b in zip(vs,vs[1:]+vs[:1]):
            k=(min(a,b),max(a,b));edges[k]=edges.get(k,0)+1;dirs[k]=dirs.get(k,0)+(1 if a<b else -1)
    if not edges or any(v!=2 for v in edges.values()) or any(dirs.values()):
        raise ValueError('Random Walk expects a closed consistently wound mesh: '+obj.name)

def _object(scene,prefix,role,side):
    o=scene.objects.get(f'{prefix} | {role} {side}')
    if o is None or o.type!='MESH' or o.hide_render:raise ValueError(f'Missing exact visible {prefix} {role} {side}')
    return o

def apply_surface(scene,prefix='D29',variant='inherited_I',include_root=False,diagnostic=False):
    """In-place, model-only, isolated scene 15; scene14 permitted explicitly in throwaway process.
    Returns a JSON-safe receipt. inherited_I validates only; no copy, no binding changes.
    include_root is an explicit contract flag for a tagged distinct iris boundary slot (optional).
    """
    if variant not in VARIANTS or not (scene.name.startswith('15 |') or diagnostic and scene.name.startswith('14 |')):
        raise ValueError('Only D29 candidate 15 or explicitly transient D29 diagnostic baseline 14')
    targets=[]
    for sid in ('R','L'):
        sc=_object(scene,prefix,'Scleral volume',sid)
        co=_object(scene,prefix,'Corneal shell',sid)
        ir=_object(scene,prefix,'Iris diaphragm',sid)
        _object(scene,prefix,'Pupil baffle',sid)
        if len(sc.material_slots)!=1 or len(co.material_slots)!=3:raise ValueError('Changed material role contract')
        geometry_guard(sc)
        attr=co.data.attributes.get('D28_OpticalBoundary')
        if not attr or attr.data_type!='INT' or attr.domain!='FACE' or len(attr.data)!=len(co.data.polygons) or any(p.material_index!=d.value for p,d in zip(co.data.polygons,attr.data,strict=True)):
            raise ValueError('Exact two-boundary optics must remain bound')
        for i,r in ((0,1.376),(1,1.376/1.336)):
            bs=[n for n in co.material_slots[i].material.node_tree.nodes if n.type=='BSDF_GLASS']
            if len(bs)!=1 or not isclose(bs[0].inputs['IOR'].default_value,r,rel_tol=1e-5):
                raise ValueError('Original A IOR must remain unchanged')
        targets.append((sc,0))
        if include_root:
            a=ir.data.attributes.get('D29_IrisBoundary')
            if len(ir.material_slots)!=2 or not a or a.domain!='FACE' or a.data_type!='INT' or len(a.data)!=len(ir.data.polygons) or {d.value for d in a.data}!={0,1} or any(p.material_index!=d.value for p,d in zip(ir.data.polygons,a.data,strict=True)):
                raise ValueError('Separate agreed root boundary required')
            geometry_guard(ir)
            targets.append((ir,1))
    originals={}
    for o,i in targets:
        if any(s!=scene for s in o.users_scene):raise ValueError('Target Object ID shared with history')
        mat=o.material_slots[i].material
        source_shader(mat)
        originals[(o,i)]=mat
    receipt={'variant':variant,'include_root':include_root,'world_units_m':scene.unit_settings.scale_length,
             'source_SSS':OLD_WEIGHT,'new_SSS':OLD_WEIGHT if variant=='inherited_I' else PROBE_WEIGHT,
             'unchanged':'base; roughness; radius; scale; IOR; emission zero; cornea; central iris/pupil; face/lids/groom/camera',
             'bindings':[],'scope':'one material parameter, not eye geometry or a full scattering parametrization'}
    if variant=='inherited_I':return receipt
    if abs(scene.unit_settings.scale_length-1)>1e-8:raise ValueError('Unexpected physical unit scale')
    copies={};changed=[]
    try:
        for (o,i),source in originals.items():
            if source not in copies:
                m=source.copy();m.name=f'D29 | SSS transport study | {len(copies)}';m.use_fake_user=False
                n=source_shader(m);socket(n,'Subsurface Weight').default_value=PROBE_WEIGHT
                copies[source]=m
            slot=o.material_slots[i];changed.append((o,i,slot.link,slot.material))
            slot.link='OBJECT';slot.material=copies[source]
            receipt['bindings'].append({'object':o.name,'slot':i,'old':source.name,'new':slot.material.name})
        for source in copies:source_shader(source)  # historical graph stays exact
    except Exception:
        for o,i,link,m in reversed(changed):
            slot=o.material_slots[i]
            if link=='DATA':slot.material=None;slot.link='DATA'
            else:slot.material=m
        raise
    return receipt
