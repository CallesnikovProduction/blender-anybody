"""Add a reversible open-contour diagnostic layer to isolated Scene 17 only.
No curve, mesh, material, camera, light or existing view-layer edits; not a tucked hairstyle.
"""
def ensure_open_contour(scene,prefix='D31'):
    if not scene.name.startswith('17 |'):
        raise ValueError('Only the isolated current portrait Scene 17 is permitted.')
    name='Daylight | scalp off (face groom)'
    if name in scene.view_layers:
        raise ValueError('Diagnostic state already exists; do not overwrite.')
    dressed=scene.view_layers['Daylight | dressed study']
    scalp=prefix+' | Scalp • native groom'; lashes=prefix+' | Lashes • native groom'; brows=prefix+' | Brows • native groom'
    def graph(lc):
        yield lc
        for c in lc.children:yield from graph(c)
    src={l.name:l for l in graph(dressed.layer_collection)}
    for exact in (scalp,lashes,brows):
        if exact not in src or src[exact].exclude:raise ValueError(f'Dressed source missing visible groom collection: {exact}')
    layer=scene.view_layers.new(name);layer.use=False;layer.material_override=dressed.material_override
    dst={l.name:l for l in graph(layer.layer_collection)}
    if src.keys()!=dst.keys():raise ValueError('Layer collection graph mismatch')
    # Reproduce the approved ordinary dressed geometry/optical collection visibility.
    for k,l in dst.items():
        old=src[k]
        for attr in ('exclude','hide_viewport','holdout','indirect_only'):
            setattr(l,attr,getattr(old,attr))
    dst[scalp].exclude=True
    assert not dst[lashes].exclude and not dst[brows].exclude
    return {'created_view_layer':name,'use_render_by_default':False,'only_visibility_difference':scalp,'facial_groom_retained':True,'note':'Scalp intentionally hidden, not restyled or physically tucked.'}
