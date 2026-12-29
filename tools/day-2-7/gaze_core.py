"""D27 static gaze construction, separate from outward optics and the immutable imported 01–12 scenes.
Requires Blender 4.3.2 + its native NumPy. World coordinates in metres; direction explicitly anterior -Y.
No images, external dependencies, animation, or automatic saving.
"""
import math,json,numpy as np,bpy
from mathutils import Vector
BACKUP_TARGET=(.0002,-.720,.02743752214)
SAFE_SHIFT_CAP=.00050 # only verified for the single fixed neutral target
EXACT_PREFIX='D26'
PARTS=('Iris diaphragm','Pupil baffle')
def capture(o):
    return np.array([list(o.matrix_world@v.co) for v in o.data.vertices],float)
def fit_bore(iris):
    """Pair actual 128-vertex bore rings (first and last) in this version. A posterior globe centre is not inferred."""
    if len(iris)!=4096:raise ValueError('Unexpected iris topology')
    front,back=iris[:128],iris[-128:]
    c0=np.mean(front,axis=0); c1=np.mean(back,axis=0); chord=c0-c1
    nr=np.linalg.norm(chord)
    if not .00020 < nr < .00030:raise ValueError('Unexpected pupil bore thickness')
    axis=chord/nr
    return c0,c1,axis
def smooth(a,b,t):
    tt=np.clip((t-a)/(b-a),0.,1.);return tt*tt*tt*(10+tt*(-15+6*tt))
def plan(scene,prefix=EXACT_PREFIX,target=BACKUP_TARGET,shift_cap=SAFE_SHIFT_CAP):
    """Compute an interior-only candidate. Adaptable target, but off-contract angular placement is rejected."""
    T=np.asarray(target,float)
    if not 0<=shift_cap<=.00121:raise ValueError('Maximum checked centre translation is ~1 mm')
    if not(-1.45<=T[1]<=-.49 and abs(T[0])<=.08 and .008<=T[2]<=.049):raise ValueError('Target outside neutral design domain')
    out={}
    for side in ('R','L'):
        objects={p:scene.objects[f'{prefix} | {p} {side}'] for p in (*PARTS,'Scleral volume','Corneal shell')}
        original={p:capture(o) for p,o in objects.items()}
        origin,back,u0=fit_bore(original['Iris diaphragm'])
        sv=original['Scleral volume'];centre=(np.min(sv,axis=0)+np.max(sv,axis=0))*.5
        new_xz=centre+(T-centre)*((origin[1]-centre[1])/(T[1]-centre[1]))
        d=new_xz-origin;d[1]=0.
        if np.linalg.norm(d)>shift_cap: d*=shift_cap/np.linalg.norm(d)
        P=origin+d;u1=(T-P)/np.linalg.norm(T-P)
        angle=math.degrees(math.acos(float(np.clip(u0@u1,-1,1))))
        if angle>5.:raise ValueError('Local tested movement cannot support excessive vergence')
        R=np.asarray(Vector(u0).rotation_difference(Vector(u1)).to_matrix(),float)
        modified={}
        for part in PARTS:
            v=original[part];rel=v-origin
            r=np.linalg.norm(rel[:,[0,2]],axis=1)
            # This common deformation field is applied to both layers. Exact rigid core incl. both bore rings;
            # fade to identity well inside the inherited genuine scleral/iris seat at r≈6.2–6.48 mm.
            w=1.-smooth(.00270,.00575,r)
            n=v+w[:,None]*(rel@R.T+d+origin-v)
            modified[part]=n
        z0,z1,d1=fit_bore(modified['Iris diaphragm'])
        assert np.linalg.norm(P-z0)<1e-8 and np.linalg.norm(d1-u1)<1e-5
        ctr=original['Corneal shell'][0]
        apex_dir=ctr-original['Corneal shell'][-1];apex_dir/=np.linalg.norm(apex_dir)
        out[side]=dict(source=objects,old=original,new=modified,declared_target_m=T.tolist(),source_pupil_m=origin.tolist(),
                       source_iris_axis=u0.tolist(),source_cornea_apex_m=ctr.tolist(),source_cornea_chord_axis=apex_dir.tolist(),
                       measured_inner_front_m=z0.tolist(),measured_inner_back_m=z1.tolist(),measured_iris_axis=d1.tolist(),
                       provisional_scleral_bounds_center_m=centre.tolist(),bore_to_target_angular_delta_deg=angle,
                       shift_applied_mm=(d*1000.).tolist())
    return out
def apply_gaze(scene,prefix=EXACT_PREFIX,target=BACKUP_TARGET,shift_cap=SAFE_SHIFT_CAP):
    """Isolate changed optical internals in a NEW candidate scene. Does not mutate scene 01..12 or save a file."""
    bpy.context.window.scene=scene;bpy.context.view_layer.update()
    specs=plan(scene,prefix,target,shift_cap);new=scene.copy();new.name='13 | H1 • Neutral convergent gaze';new.use_fake_user=True
    edited=bpy.data.collections.new('D27 | H1 convergent internals');new.collection.children.link(edited)
    omit=set()
    for s,q in specs.items():
        omit.update(q['source'][p] for p in PARTS)
    def collection(parent,src):
        dst=bpy.data.collections.new('D27 | retained '+src.name);parent.children.link(dst)
        dst.hide_render=src.hide_render;dst.hide_viewport=src.hide_viewport
        for obj in src.objects:
            if obj not in omit:dst.objects.link(obj)
        for ch in src.children:
            if any(v in omit for v in ch.all_objects):collection(dst,ch)
            else:dst.children.link(ch)
        return dst
    for src in list(new.collection.children):
        if src==edited or not any(v in omit for v in src.all_objects):continue
        new.collection.children.unlink(src);collection(new.collection,src)
    variant={}
    datums=bpy.data.collections.new('D27 | Witness axes (optional)');datums.hide_render=True;new.collection.children.link(datums)
    def empty(name,p,d=None):
        a=bpy.data.objects.new(name,None);datums.objects.link(a);a.empty_display_type='ARROWS' if d is not None else 'SPHERE';a.empty_display_size=.010 if d is not None else .012
        a.location=p
        if d is not None:a.rotation_mode='QUATERNION';a.rotation_quaternion=Vector(d).to_track_quat('Z','Y')
        a.hide_render=True
        return a
    T=np.asarray(target,float);empty('D27 | Shared neutral point',T)
    for side,q in specs.items():
        p=q['measured_inner_front_m'];u=q['measured_iris_axis']
        a=empty('D27 | Effective bore axis '+side,p,u);a['definition']='Actual measured direction of 128 paired iris bore points, not corneal gaze/anatomical visual axis.'
        a=empty('D27 | Fixed cornea chord '+side,q['source_cornea_apex_m'],q['source_cornea_chord_axis']);a['definition']='Provisional outer optical chord unchanged; not silently turned with the pupil.'
        variant[side]={}
        for role in PARTS:
            ref=q['source'][role];ob=ref.copy();ob.data=ref.data.copy();edited.objects.link(ob);ob.name=f'D27 | {role} {side}'
            assert ob.data.shape_keys is None
            # Raw original coords remain in Basis. Reversible relative key is one static pose, not animation.
            zero=ob.shape_key_add(name='Basis',from_mix=False)
            sculpt=ob.shape_key_add(name='D27 | Common target',from_mix=False);sculpt.relative_key=zero
            inv=ob.matrix_world.inverted()
            for k,w in enumerate(q['new'][role]):sculpt.data[k].co=inv@Vector(w)
            sculpt.value=1.;ob['scope']='Neutral static morph; retained exterior iris/baffle contact field and inherited optical materials.'
            variant[side][role]=ob.name
    for view in new.view_layers:
        for layer in view.layer_collection.children:
            if layer.name==datums.name:layer.exclude=True
    return new,specs,variant

def apply_gaze_in_place(scene,prefix='D27',target=BACKUP_TARGET,shift_cap=SAFE_SHIFT_CAP):
    """Apply only four local relative keys to an already-isolated candidate (normally Scene 13).
    Refuses original/historical scenes, objects shared with another scene, missing component names, or existing keys.
    It adds no Scene, camera, light, marker, modifier, animation, or materials. It saves nothing.
    Call once on clean copies; pass matched <prefix> names for all eight eye components.
    Return only a JSON-compatible measurement record.
    """
    if not np.allclose(np.asarray(target,float),np.asarray(BACKUP_TARGET,float),rtol=0.,atol=1e-7):
        raise ValueError('Integrated mode is restricted to the measured static common target. Use plan() for new diagnostics.')
    if not 0.<=shift_cap<=SAFE_SHIFT_CAP:
        raise ValueError(f'Integrated shift limited to {SAFE_SHIFT_CAP*1000.:.2f} mm; 1.00-mm experiment failed corneal clearance.')
    if not scene.name.startswith('13 |'):
        raise ValueError(f'Expected a dedicated editable Scene 13, not {scene.name!r}')
    win=bpy.context.window
    previous=win.scene
    try:
        win.scene=scene
        bpy.context.view_layer.update()
        keys=[scene.objects[f'{prefix} | {role} {side}'] for side in ('R','L') for role in PARTS]
        for ob in keys:
            if set(ob.users_scene)!={scene}:
                raise ValueError(f'Refusing shared object {ob.name!r}. Copy the object to a private candidate first.')
            if ob.data.shape_keys is not None:
                raise ValueError(f'{ob.name!r} already has keys; apply once to clean originals.')
        specs=plan(scene,prefix=prefix,target=target,shift_cap=shift_cap)
        result={}
        for side,q in specs.items():
            result[side]={k:v for k,v in q.items() if k not in {'source','old','new'}}
            result[side]['modified_objects']={}
            for role in PARTS:
                ob=q['source'][role]
                ref_inv=ob.matrix_world.inverted()
                # Some copied objects still point to historical Mesh data. Detach before adding keys.
                ob.data=ob.data.copy()
                basis=ob.shape_key_add(name='Basis',from_mix=False)
                pose=ob.shape_key_add(name='D27 | Common target',from_mix=False)
                pose.relative_key=basis
                for i,w in enumerate(q['new'][role]):
                    pose.data[i].co=ref_inv@Vector(w)
                pose.value=1.
                pose.slider_min=0.;pose.slider_max=1.
                result[side]['modified_objects'][role]=ob.name
        return result
    finally:
        win.scene=previous
