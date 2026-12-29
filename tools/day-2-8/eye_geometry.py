"""DAY-2-8 · a separately editable anterior optical unit. Blender 4.3.2 / ndarray.
World metres, anterior -Y. Geometry only; no available external resources or included images."""
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import bpy, numpy as np, math
TARGET=(.0002,-.720,.02743752214)
PARTS=('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle','Optical axis')
FO='FaceFit and folded lid margins'
# Non-person-specific neutral trial, in metres; positions fit immutable S13 aperture/seating.
SHIFT=.00120
APEX={'R':-.03911,'L':-.03956}
T=.000530
RAX=.00805
RAZ=.00825
AQUEOUS=.00160

def smooth(a,b,x):
    t=np.clip((x-a)/(b-a),0.,1.)
    return t**3*(10+t*(-15+6*t))

def unit(x):
    return x/np.linalg.norm(x)

def world(o, basis=True):
    src=o.data.shape_keys.key_blocks[0].data if basis and o.data.shape_keys else o.data.vertices
    return np.array([o.matrix_world@v.co for v in src],dtype=float)

def topology(o):
    return np.array([tuple(p.vertices) for p in o.data.polygons],dtype=int)

def lid_loop(face, side):
    g=face.vertex_groups[f'E24 {side} | rim']; ids={v.index for v in face.data.vertices if any(x.group==g.index for x in v.groups)}
    adj={i:[] for i in ids}
    for e in face.data.edges:
        a,b=e.vertices
        if a in ids and b in ids:adj[a].append(b);adj[b].append(a)
    assert len(ids)==64 and all(len(u)==2 for u in adj.values())
    loop=[min(ids),min(adj[min(ids)])]
    while len(loop)<len(ids):
        loop.append(next(i for i in adj[loop[-1]] if i!=loop[-2]))
    assert len(set(loop))==64 and loop[0] in adj[loop[-1]]
    face_eval=face.evaluated_get(bpy.context.evaluated_depsgraph_get())
    b=np.array([face_eval.matrix_world@face_eval.data.vertices[i].co for i in loop])
    return np.array(loop),b

def signed_distance(x,p):
    q=np.roll(p,-1,axis=0);e=q-p;h=x[:,None,:]-p
    t=np.clip((h*e).sum(2)/(e*e).sum(1),0,1)
    d=np.linalg.norm(h-t[:,:,None]*e,axis=2).min(1)
    crosses=(p[None,:,1]>x[:,1,None]) != (q[None,:,1]>x[:,1,None])
    den=np.where(abs(e[:,1])>1e-9,e[:,1],1e-9)
    within=((crosses & (x[:,0,None] < p[:,0]+e[:,0]*(x[:,1,None]-p[:,1])/den)).sum(1) % 2)==1
    return np.where(within,d,-d)

def frame(a):
    ex=unit(np.cross(np.array([0.,0.,1.]),a))
    ez=np.cross(a,ex)
    return ex,ez

def design(scene,prefix,shift=SHIFT):
    """Computes one C²/eased graph field per eye and native replay data; no writes."""
    assert 0.<=shift<=.00220
    face=scene.objects[f'{prefix} | {FO}']
    F=face.evaluated_get(bpy.context.evaluated_depsgraph_get());fD=np.array([F.matrix_world@v.co for v in F.data.vertices])
    fBVH=BVHTree.FromPolygons(fD,topology(F),all_triangles=True)
    ans={}
    for side in 'RL':
        o={name:scene.objects[f'{prefix} | {name} {side}'] for name in PARTS}
        C,I,P=(world(o[n]) for n in ('Corneal shell','Iris diaphragm','Pupil baffle'))
        assert tuple(map(len,(C,I,P))) == (7042,4096,6402)
        ids,rim=lid_loop(face,side)
        s0=C[0].copy()
        zs=np.median(rim[:,2]);ci=s0.copy()
        # Half-capacity shift toward each unoccluded inherited aperture, not a mirrored replant.
        dz=float(np.clip(.30*(zs-s0[2]),-.00022,.00022))
        ci+=np.array([shift,0.,dz]);ci[1]=APEX[side]
        a=unit(np.array(TARGET)-ci);ex,ez=frame(a)
        # One spatial line: posterior pole and front iris-ring centroid derived from same line,
        # not independently fudged XZ. New shell uses graph charts with exact shared central differential.
        ii=ci-a*(T+AQUEOUS);ib=ii-a*.00024
        dx,dz0=(C-ci)[:,0],(C-ci)[:,2]
        rC=np.linalg.norm((C-s0)[:,[0,2]],axis=1)
        sd=signed_distance(C[:,[0,2]],rim[:,[0,2]])
        # No edit at the true folded-edge band, outside the XZ aperture, or in the inherited collar.
        wC=(1-smooth(.00325,.00584,rC))*smooth(.00042,.00142,sd)
        wC[3457:3585]=0.
        newC=C.copy()
        mx,mz=a[[0,2]]/(-a[1])
        rx=dx;rz=dz0
        s=.5*(rx**2/RAX+rz**2/RAZ)
        asph=.114*((rx**2+rz**2)**2)/(.0055**3)
        targetfront=ci[1]+mx*dx+mz*dz0+s+asph
        # Posterior surface is modeled, not opaque filled glass. Back chart offset in Y for prescribed axis thickness;
        # mild radius-dependent thickening (~0.04 mm at r2.5) leaves both boundaries true.
        backThickness=T/(-a[1])+.040*((dx**2+dz0**2)/.0061)
        desired=targetfront.copy();desired[3585:]+=backThickness[3585:]
        newC[:,1]+=wC*(desired-C[:,1])
        # Cross-sectional annulus: rigid annular bore up to 2.75mm; analytic interior slopes
        # and a finish to the exact original seating extent (last two outer rings no move).
        basei=I[:128].mean(0);u=I-basei
        rI=np.linalg.norm(u[:,[0,2]],axis=1);ang=np.arctan2(u[:,2],u[:,0])
        wI=1-smooth(.00275,.00640,rI)
        dep=.000021*np.square(np.maximum(0.,(rI-.00264)*1e3))
        dep[2048:]+=.000240
        dest=ii+rI[:,None]*(np.cos(ang)[:,None]*ex+np.sin(ang)[:,None]*ez)-dep[:,None]*a
        newI=I+wI[:,None]*(dest-I)
        # Preserve the annular rim spline as far as anatomy allows. Constrain the *paired*
        # iris front/back rings behind rebuilt glass and lids; there must be a real interval.
        # Intersect from posterior to the first glass face (the oriented BACK, nearest the iris).
        glass=BVHTree.FromPolygons(newC,topology(o['Corneal shell']),all_triangles=True)
        ir0=newI[:2048]
        offsets=np.zeros(2048)
        for j,r in enumerate(ir0):
            ray=(r[0],-.021,r[2])
            ob=glass.ray_cast(ray,(0,-1,0),.029)[0]
            ft=fBVH.ray_cast(ray,(0,-1,0),.029)[0]
            if ob is not None:
                offsets[j]=max(offsets[j],ob.y+.000245-r[1])
            if ft is not None:
                offsets[j]=max(offsets[j],ft.y+.000160-r[1])
        # No ring movement across posterior thickness axis in the optical bore.
        # Standard witness check fails early if the core cannot support a shared axis.
        aoff=offsets.reshape((16,128));raw=aoff.copy()
        if np.max(aoff[0])>.000030:
            raise ValueError(f'{side}: physical chamber and original lid drove rigid bore back by {aoff[0].max()*1e3:.3f} mm')
        aoff[0]=0.
        # Grow the support of any required offset conservatively; keep collars unmodified
        # and blend around the thin isolated regions rather than merely clipping triangles.
        aoff[1:14]=np.maximum(aoff[1:14],.80*np.maximum(raw[:13],raw[2:15]))
        for _ in range(3):
            aa=(aoff+np.roll(aoff,1,axis=1)+np.roll(aoff,-1,axis=1))/3.
            aoff[1:14]=np.maximum(aoff[1:14],aa[1:14])
        aoff[-1]=0.
        newI[:2048,1]+=aoff.reshape(-1)
        newI[2048:,1]+=aoff[::-1].reshape(-1)
        de=Vector((0.,-1.,0.)).rotation_difference(Vector(a)).to_matrix()
        oldi=basei
        newP=(P-oldi)@np.asarray(de,float).T+ii
        # Distal backing only; keep a genuine dark well behind the bore.
        # Not a surface patch painted over the iris. No cap in the anterior chamber.
        newP-=.00016*a
        roles=np.full(len(o['Corneal shell'].data.polygons),2,int)
        for j,f in enumerate(topology(o['Corneal shell'])):
            if int(f.max())<=3456:roles[j]=0
            elif int(f.min())>=3585:roles[j]=1
        assert tuple(np.bincount(roles))==(6784,6784,512)
        du=unit(newI[:128].mean(0)-newI[-128:].mean(0))
        assert du@a>1-1e-8
        ans[side]=dict(objects=o,old={'Corneal shell':C,'Iris diaphragm':I,'Pupil baffle':P},
           new={'Corneal shell':newC,'Iris diaphragm':newI,'Pupil baffle':newP},surface_roles=roles,
           cornea_axes={'virtual_front_pole_m':ci.tolist(),'virtual_back_pole_m':(ci-T*a).tolist(),'towards_target':a.tolist(),'iris_bore_center_m':ii.tolist(),'iris_rear_bore_center_m':ib.tolist(),
                        'u_local_x':ex.tolist(),'v_local_z':ez.tolist(),'common_target_m':list(TARGET),
                        'front_radius_x_mm':RAX*1000,'front_radius_z_mm':RAZ*1000,'prescribed_apex_thickness_mm':T*1000,'design_aqueous_axial_gap_mm':AQUEOUS*1000,
                        'corneal_exact_collars_vertex_range':[[3329,3712]]},
           rim_ids=ids,rim=rim,w=wC)
    return ans

def slots_for_cornea(o):
    source=o.material_slots[0].material
    if source is None:raise RuntimeError('No inherited optical material')
    # Crucially append to detached mesh only; keep lightweight and under Surface ownership thereafter.
    for region in ('BACK','COLLAR'):
        o.data.materials.append(source)
    for s in o.material_slots:
        s.link='DATA';s.material=source

def apply_eye_geometry(scene,prefix='D28'):
    """Apply only author-owned components to a unique copy, under matching D28 names.
    Scene 14 only. Does not create a scene, save, change lights/cameras/tissue/sclera or assign new shader logic.
    Return portable millimetre/metre contract for downstream QA; caller owns source copying."""
    if not scene.name.startswith('14 |'):
        raise ValueError('D28 requires an isolated named scene 14')
    w=bpy.context.window;previous=w.scene;w.scene=scene
    bpy.context.view_layer.update()
    ans=design(scene,prefix)
    try:
        # Validate every object before mutating any.
        for s,q in ans.items():
            for role in (*q['new'], 'Optical axis'):
                ob=q['objects'][role]
                if set(ob.users_scene)!={scene} or ob.get('D28 aperture-axis version'):
                    raise ValueError(f'Refusing shared or already-built object {ob.name}')
        contract={}
        for side,z in ans.items():
            q=z['cornea_axes'];u=np.array(q['towards_target']);P=np.array(q['virtual_front_pole_m']);I=np.array(q['iris_bore_center_m'])
            ex=np.array(q['u_local_x']);ez=np.array(q['v_local_z'])
            for role,v in z['new'].items():
                o=z['objects'][role];old_slots=[(s.link,s.material) for s in o.material_slots]
                o.data=o.data.copy()
                if o.data.shape_keys: o.shape_key_clear()
                for slot,(link,material) in zip(o.material_slots,old_slots):
                    slot.link=link;slot.material=material
                # Keep topology/UV on all pieces, physical surfaces as native editable meshes.
                inv=o.matrix_world.inverted()
                saved=np.array([inv@Vector(a) for a in v],dtype=np.float32)
                o.data.vertices.foreach_set('co',saved.ravel())
                o.data.update()
                if role=='Corneal shell':
                    slots_for_cornea(o)
                    at=o.data.attributes.new('D28_OpticalBoundary','INT','FACE')
                    at.data.foreach_set('value',z['surface_roles'].astype(np.int32))
                    o.data.polygons.foreach_set('material_index',z['surface_roles'].astype(np.int32))
                    for a in ('D28 Optic FRONT', 'D28 Optic BACK','D28 Fixed collar'):
                        o.vertex_groups.new(name=a)
                    o.vertex_groups['D28 Optic FRONT'].add(list(range(0,3457)),1.,'REPLACE')
                    o.vertex_groups['D28 Optic BACK'].add(list(range(3585,7042)),1.,'REPLACE')
                    o.vertex_groups['D28 Fixed collar'].add([i for i in range(len(v)) if z['w'][i]==0],1.,'REPLACE')
                if role=='Iris diaphragm':
                    uv=o.data.uv_layers.new(name='D28_OPTICAL_UV');o.data.uv_layers.active=uv
                    b=v-I;scale=.032
                    vw=np.column_stack((.5+b@ex/scale,.5+b@ez/scale))
                    index=np.empty(len(o.data.loops),dtype='i');o.data.loops.foreach_get('vertex_index',index)
                    uv.uv.foreach_set('vector',vw[index].astype('f').ravel())
                o['D28 aperture-axis version']='G; static revised anterior complex'
            marker=z['objects']['Optical axis']
            marker.location=Vector(P);marker.rotation_mode='QUATERNION'
            marker.rotation_quaternion=Vector(u).to_track_quat('Z','Y')
            marker['D28 aperture-axis version']='virtual verified pole, +local Z is anterior optic axis'
            marker['target_m']=list(TARGET)
            contract[side]=dict(q,roles={k:v.name for k,v in z['objects'].items()},cornea_face_counts=list(map(int,np.bincount(z['surface_roles']))),
                    edited_vertex_count={k:int(np.count_nonzero(np.linalg.norm(v-z['old'][k],axis=1)>1e-8)) for k,v in z['new'].items()},
                    max_displacement_mm={k:float(np.linalg.norm(v-z['old'][k],axis=1).max()*1e3) for k,v in z['new'].items()})
        return contract
    finally:
        w.scene=previous
