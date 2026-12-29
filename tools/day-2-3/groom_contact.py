"""Private read-only baseline B / candidate-layer contact verification."""
import argparse, sys, json, hashlib, math
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
p=argparse.ArgumentParser()
p.add_argument('--out',required=True)
p.add_argument('--alt',nargs=2,default=['EXP C | Face','EXP C | Cervical support and linked cheek rim'])
p.add_argument('--alt-file',type=Path,help='Optional file whose exact --alt objects are loaded in memory, not saved')
p.add_argument('--name',default='C')
p.add_argument('--render',action='store_true')
p.add_argument('--segments',action='store_true')
a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
out=Path(a.out).resolve(); here=Path(__file__).resolve().parent
if out.parent!=here: raise SystemExit('write only below tool folder')
out.mkdir(exist_ok=True,mode=0o700)
unit=bpy.context.scene.unit_settings.scale_length
form=[bpy.data.objects[n] for n in ('ChippaFaceFit','D22 | D22B_IntegratedCervicalSupport')]
src_hash=hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest()
alt_hash=src_hash
if a.alt_file:
    alt_hash=hashlib.sha256(a.alt_file.read_bytes()).hexdigest()
    with bpy.data.libraries.load(str(a.alt_file),link=False) as (src,dst):
        assert set(a.alt)<=set(src.objects)
        dst.objects=a.alt
    alt=dst.objects
else: alt=[bpy.data.objects[n] for n in a.alt]
H=['Chippa fibers','Chippa sparse outer fibers'];Guide='Chippa root guide display'
Brows={'Brows • broader freely editable fibers':(30,5), 'ChippaCosmetic_BrowDensity_L':(42,6), 'ChippaCosmetic_BrowDensity_R':(42,6)}
Shells=['ChippaCosmetic_BrowBody_L','ChippaCosmetic_BrowBody_R']
groom={n:bpy.data.objects[n] for n in H+[Guide]+list(Brows)+Shells}
# Original appearance scene verifies which saved assets really exist and are active; isolated
# candidate render temporarily links the same hair, whose original file/coordinates remain untouched.
appearance=bpy.data.scenes['05 | DAY-2-2 • appearance']
assert all(n in appearance.objects for n in groom)
saved_scenes={s.name:{'native_hair':all(n in s.objects for n in H),'alt_face':alt[0].name in s.objects} for s in bpy.data.scenes}
def evalmesh(o):
    # Linked in disposable collection to obtain an evaluated mesh for both B and normally-inactive C.
    ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get()); me=ev.to_mesh()
    verts=[ev.matrix_world@v.co for v in me.vertices]
    faces=[tuple(p.vertices) for p in me.polygons]
    ev.to_mesh_clear()
    return verts,faces
hold=bpy.data.collections.new('D23 contact evaluation only')
bpy.context.scene.collection.children.link(hold)
for o in form+alt:hold.objects.link(o)
bpy.context.view_layer.update()
meshes=[evalmesh(o) for o in form+alt]
bvh=[BVHTree.FromPolygons(v,f) for v,f in meshes]
def hit(t,v):
    p,n,k,d=t.find_nearest(v)
    return p,n,k,d
def pair_gap(samples,is_face):
    T=[[bvh[0]],[bvh[2]]] if is_face else [bvh[:2],bvh[2:]]
    d=[];p=[]; sign=[]
    for group in T:
        nearest=[min((hit(t,v) for t in group),key=lambda q:q[3]) for v in samples]
        d.append(np.array([q[3] for q in nearest])*1000*unit)
        p.append(np.array([q[0] for q in nearest])*1000*unit)
        sign.append(np.array([(v-q[0]).dot(q[1]) for v,q in zip(samples,nearest)])*1000*unit)
    dd=d[1]-d[0];ps=np.linalg.norm(p[1]-p[0],axis=1)
    def r(a):
        return {key:float(v) for key,v in zip(('min','p50','p95','max'),np.quantile(a,(0,.5,.95,1)))}
    worst=int(np.argmax(np.abs(dd)))
    cross={'pos_to_neg':int(sum((sign[0]>.02)&(sign[1]<-.02))),
           'neg_to_pos':int(sum((sign[0]<-.02)&(sign[1]>.02))),
           'raw_local_sign_changes':int(sum((sign[0]<0)!=(sign[1]<0))),
           'threshold_mm':.02}

    return {'size':len(samples),'old_gap_mm':r(d[0]),'new_gap_mm':r(d[1]),'old_local_normal_offset_mm':r(sign[0]),'new_local_normal_offset_mm':r(sign[1]),'delta_gap_mm':r(dd),'abs_delta_gap_mm':r(np.abs(dd)),'closest_point_motion_mm':r(ps),'samples_abs_delta_gt_0.05mm':int(sum(abs(dd)>.05)),'samples_abs_delta_gt_0.25mm':int(sum(abs(dd)>.25)),'local_sign_crossing':cross,'largest_delta_sample':{'index':worst,'xyz_mm':(np.array(samples[worst])*1000*unit).tolist(),'old_new_gap_mm':[float(d[0][worst]),float(d[1][worst])]}}
def scalp_roof(samples):
    offsets=[]
    for group in (bvh[:2],bvh[2:]):
        z=[]
        for v in samples:
            points=[t.ray_cast(Vector((v.x,v.y,.4)),Vector((0,0,-1)),1.)[0] for t in group]
            z.append((v.z-max(q.z for q in points if q is not None))*1000*unit if any(q is not None for q in points) else np.nan)
        offsets.append(np.array(z))
    z0,z1=offsets;ok=np.isfinite(z0)&np.isfinite(z1); delta=z1-z0
    return {'compared':int(sum(ok)), 'misses_B_alt':[int(sum(~np.isfinite(z))) for z in offsets],
            'max_abs_delta_mm':float(np.nanmax(abs(delta))),
            'above_0_to_below_0':int(sum((z0>0)&(z1<0))), 'below_0_to_above_0':int(sum((z0<0)&(z1>0))),
            'above_1mm_B_alt':[int(sum(z>1)) for z in offsets]}
report={'blender':bpy.app.version_string,'baseline_sha':src_hash,'candidate_sha':alt_hash,'candidate':a.name,'actual_appearance_scene':appearance.name,'method':'Closest-point query on evaluated scene world mesh; positive/negative projection relative to local oriented normal is not a robust inside test for open meshes. Gap not collision. All same world-space sample positions, same stored groom.', 'units_to_m':unit,'surfaces':{},'groom':{}}
for i,(old,new) in enumerate(zip(form,alt)):
    vo,fo=meshes[i];vn,fn=meshes[i+2]
    s={'B':old.name,a.name:new.name,'n_B':len(vo),'n_alt':len(vn),'same_connectivity':fo==fn}
    if fo==fn:
        delta=np.linalg.norm(np.array(vo)-np.array(vn),axis=1)*1000*unit;ix=int(np.argmax(delta))
        s.update(max_vertex_delta_mm=float(delta[ix]),count_gt_0_05mm=int(sum(delta>.05)),worst_xyz_mm=(np.array(vo[ix])*1000*unit).tolist())
    report['surfaces'][old.name]=s
for n,o in groom.items():
    d=o.data; R={'binding':{'parent':getattr(o.parent,'name',None),'mods':[m.name for m in o.modifiers],'constraints':[m.name for m in o.constraints]}}
    if o.type=='CURVES':
        R['binding'].update(surface=getattr(d.surface,'name',None),attributes=[x.name for x in d.attributes])
        S=[o.matrix_world@c.points[0].position for c in d.curves]
        R['roots']=pair_gap(S,False); R['roof_comparison']=scalp_roof(S)
        if n in H:
            # Early emergence and possible temple grazing, distinct from strict roots.
            early=[o.matrix_world@c.points[j].position for i,c in enumerate(d.curves) if i%7==0 for j in (3,7,14) if j<len(c.points)]
            region=lambda p:abs(p.x)>=.045 and p.y<.03 and -.015<p.z<.068
            temple=[point for i,c in enumerate(d.curves) if i%7==0 for j in range(7,len(c.points),7) if region(point:=o.matrix_world@c.points[j].position)]
            R['early_shaft_sample']=pair_gap(early,False)
            if temple:R['temple_shaft_sample']=pair_gap(temple,False)
    else:
        V=[o.matrix_world@v.co for v in d.vertices]
        if n in Brows:
            count,step=Brows[n];assert len(V)%count==0
            parents=list(range(len(V)))
            def find(x):
                while parents[x]!=x:x=parents[x]
                return x
            for e in d.edges:
                l,r=e.vertices;parents[find(l)]=find(r)
            assert all(len({find(j) for j in range(i,i+count)})==1 for i in range(0,len(V),count))
            assert len({find(x) for x in range(0,len(V),count)})==len(V)//count
            centers=[sum(V[i:i+step],Vector((0,0,0)))/step for i in range(0,len(V),count)]
            R['roots']=pair_gap(centers,True)
            R['root_rings']=pair_gap([V[j] for i in range(0,len(V),count) for j in range(i,i+step)],True)
        else:R['ribbon_samples']=pair_gap(V,True)
    report['groom'][n]=R
# Explicitly restate scene composition instead of calling hair visible in the saved experimental scene.
if a.segments:
    # Every centerline segment whose AABB overlaps touched triangle B/D AABBs (side-specific).
    # Hair radius and Blender interpolation are not included. Candidate topology must match.
    touched=[[],[]]
    for i in range(2):
        vs,fs=meshes[i];vk,fk=meshes[i+2];assert fs==fk
        vs,vk=np.asarray(vs),np.asarray(vk)
        changed=set(np.where(np.linalg.norm(vs-vk,axis=1)>1e-7)[0])
        for f in fs:
            if changed.isdisjoint(f):continue
            F=list(f); pts=np.concatenate([vs[F],vk[F]],axis=0)
            touched[int(np.mean(pts[:,0])>=0)].extend(pts)
    boxes=[(np.min(g,axis=0),np.max(g,axis=0)) for g in touched if len(g)]
    def segments(o):
        d=o.data;P=np.empty(len(d.points)*3,dtype=np.float32);d.attributes['position'].data.foreach_get('vector',P)
        M=np.array(o.matrix_world);P=P.reshape(-1,3)@M[:3,:3].T+M[:3,3]
        valid=np.ones(len(P)-1,dtype=bool);end=np.cumsum([len(c.points) for c in d.curves],dtype=int)-1
        valid[end[:-1]]=False;lo=np.minimum(P[1:],P[:-1]);hi=np.maximum(P[1:],P[:-1])
        overlap=np.zeros(len(lo),dtype=bool)
        for a,b in boxes:overlap|=np.all((lo<=b)&(hi>=a),axis=1)
        was=new=both=studied=0
        for i in np.flatnonzero(valid&overlap):
            v=Vector(P[i]);vec=Vector(P[i+1])-v;length=vec.length
            if length<1e-9:continue
            direction=vec/length
            b=any(t.ray_cast(v,direction,length)[0] is not None for t in bvh[:2])
            c=any(t.ray_cast(v,direction,length)[0] is not None for t in bvh[2:])
            was+=b;new+=c;both+=b and c;studied+=1
        return {'centerline_segments_local':studied,'hits_B':int(was),'hits_alt':int(new),
                'new_hit':int(new-both),'no_longer_hit':int(was-both)}
    report['local_centerline_segments']={n:segments(groom[n]) for n in H}
report['other_saved_scenes']=saved_scenes
(out/'contact.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
print('CONTACT_COMPLETE')
if not a.render:sys.exit(0)
s=bpy.data.scenes.new('D23 render only')
s.render.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=16;s.cycles.seed=19;s.cycles.use_denoising=False;s.cycles.max_bounces=2
s.render.threads_mode='FIXED';s.render.threads=2
s.render.resolution_x=304;s.render.resolution_y=368;s.render.resolution_percentage=100
s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGBA';s.render.film_transparent=True
s.render.use_compositing=False;s.view_settings.view_transform='AgX';s.view_settings.exposure=0;s.view_settings.gamma=1
world=bpy.data.worlds.new('D23 neutral');world.use_nodes=True;world.node_tree.nodes.get('Background').inputs[0].default_value=(.24,.24,.24,1);world.node_tree.nodes.get('Background').inputs[1].default_value=.38;s.world=world
def diffuse(name,rgb):
    m=bpy.data.materials.new(name);m.use_nodes=True
    nd=m.node_tree.nodes.get('Principled BSDF');nd.inputs['Base Color'].default_value=rgb+(1,);nd.inputs['Roughness'].default_value=.85
    return m
clay=diffuse('Diagnostic gray',(.46,.46,.46));hm=diffuse('Diagnostic hair',(.063,.048,.042))
def add(o,material=None):
    cp=o.copy();cp.data=o.data.copy();cp.hide_render=False;s.collection.objects.link(cp)
    if material:
        cp.data.materials.clear();cp.data.materials.append(material)
        if cp.type=='MESH':
            for poly in cp.data.polygons:poly.material_index=0
    return cp
hair=[add(groom[n],hm) for n in H]
# Correct eye aperture inserts maintain the same evidence in both toggles, not used as probes.
for n in ('Eye aperture and iris • approximate L','Eye aperture and iris • approximate R'):add(bpy.data.objects[n])
lamps=[add(bpy.data.objects[n]) for n in ('Neutral Key','Neutral Fill','Neutral Rim')]
camera=add(bpy.data.objects['three-quarter-left']); camera.data.lens=54;s.camera=camera
B=[add(o,clay) for o in form]; C=[add(o,clay) for o in alt]
for name,vs in [('B',B),(a.name,C)]:
    for o in B+C:o.hide_render=o not in vs
    for Hname in ('off','on'):
        for o in hair:o.hide_render=Hname=='off'
        s.render.filepath=str(out/(name+'__hair_'+Hname+'.png'));bpy.ops.render.render(scene=s.name,write_still=True)
print('RENDER_COMPLETE')
