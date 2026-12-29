"""Private read-only grooming clearance and silhouette probe; run from Blender after loading an explicit scene."""
import argparse, csv, hashlib, json, math, sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
p=argparse.ArgumentParser()
p.add_argument('--out',required=True,type=Path);p.add_argument('--render',action='store_true')
p.add_argument('--compare',type=Path);p.add_argument('--mesh',nargs='+',default=['ChippaFaceFit','GenericCraniumClosure','GenericNeckShoulderWitness'])
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]); out=a.out.resolve()
HERE=Path(__file__).resolve().parent
if out.parent!=HERE:raise ValueError('output must be an immediate child of this tool directory')
out.mkdir(exist_ok=True)
src=Path(bpy.data.filepath);source_hash=hashlib.sha256(src.read_bytes()).hexdigest()
fiber_names=['Chippa fibers','Chippa sparse outer fibers','Chippa root guide display']
geo=[bpy.data.objects[n] for n in a.mesh]
fib=[bpy.data.objects[n] for n in fiber_names]
dg=bpy.context.evaluated_depsgraph_get()
UNIT=float(bpy.context.scene.unit_settings.scale_length)
def BV(o):
    ev=o.evaluated_get(dg);mesh=ev.to_mesh()
    verts=[ev.matrix_world@v.co for v in mesh.vertices];fs=[list(poly.vertices) for poly in mesh.polygons]
    t=BVHTree.FromPolygons(verts,fs)
    ev.to_mesh_clear()
    return t
trees=[BV(o) for o in geo]
def nearest(v):
    ds=[t.find_nearest(v) for t in trees]; k=min(range(len(ds)), key=lambda k:ds[k][3])
    return ds[k][3]*1000*UNIT,k
def met(vals):
    v=np.asarray(vals)
    return dict(n=len(v),p50_mm=round(float(np.median(v)),4),p95_mm=round(float(np.percentile(v,95)),4),max_mm=round(float(np.max(v)),4),gt_1mm=int(np.sum(v>1)),gt_3mm=int(np.sum(v>3)),gt_5mm=int(np.sum(v>5))) if len(v) else {'n':0}
B= dict(schema='D22H0.2',scene_sha=source_hash,src_name=src.name,blender=bpy.app.version_string,unit=UNIT,skin_surfaces=a.mesh,fibers={},counts_by_object={})
NP={};signed_disclaimer='All separations are unsigned closest-point distances to the union of listed surfaces (including the seam/neck). A root may be above OR inside; this is not collision or follicle evidence.'
B['distance_note']=signed_disclaimer
for idx,o in enumerate(fib):
    d=o.data; key='c'+str(idx)
    # First CV is the modeled strand origin. Record all root coordinates, ranges, and genuine binding attributes.
    R=[];di=[];ci=[];sr=[];si=[];sc=[];cvmap=[]; s_reg=[]
    for i,c in enumerate(d.curves):
        pts=c.points
        v=o.matrix_world@pts[0].position
        dist,k=nearest(v)
        R.append(tuple(v));di.append(dist);ci.append(k)
        if i%7==0 or idx>0:
            for j in range(7,len(pts),7):
                u=o.matrix_world@pts[j].position
                dis,z=nearest(u)
                # Defined in scene coordinates, +Y posterior, +Z superior, not source-photo landmarks.
                if abs(u.x)>.05 and u.y<.04 and -.015<u.z<.065: region=0
                elif u.y>=.04 and u.z>=-.05: region=1
                elif u.y>=.02 and -.16<u.z<-.05: region=2
                else: region=3
                sr.append(tuple(u));si.append(dis);sc.append(z);cvmap.append((i,j));s_reg.append(region)
    R=np.array(R);di=np.array(di);ci=np.array(ci);sd=np.array(si);sg=np.array(s_reg)
    NP.update({key+'roots':R,key+'dist':di,key+'owner':ci,key+'shaftdist':sd,key+'shaftroi':sg,key+'shaftowner':np.array(sc),key+'shaftcv':np.array(cvmap),key+'shaftxyz':np.array(sr)})
    groups={
        '01 anterior strip (Y < -20 mm)':R[:,1]<-.020,
        '02 middle strip (-20 <= Y < 40 mm)':(R[:,1]>=-.020)&(R[:,1]<.040),
        '03 posterior strip (Y >= 40 mm)':R[:,1]>=.040}
    data=dict(curves=len(d.curves),points=len(d.points),attributes=[(t.name,t.domain,t.data_type) for t in d.attributes],surface=getattr(getattr(d,'surface',None),'name',None),surface_uvmap=getattr(d,'surface_uv_map',None),parent=getattr(o.parent,'name',None),modifiers=[m.name for m in o.modifiers],constraints=[c.name for c in o.constraints],root_world_extent_mm=np.round(np.array([R.min(axis=0),R.max(axis=0)])*1000*UNIT,3).tolist(),all_roots=met(di),root_by_surface={n:met(di[ci==q]) for q,n in enumerate(a.mesh)},root_by_region={n:met(di[g]) for n,g in groups.items()},shaft_by_region={n:met(sd[sg==q]) for q,n in enumerate(['temporal','occipital','nape','other'])})
    # Top-down roof is the uppermost tested mesh at the root XY. On this central crown strip
    # a vertical offset distinguishes roots above/below the envelope; not scalp-normal distance.
    raw=[]
    for x,y,z in R:
        roof=[t.ray_cast(Vector((x,y,.4)),Vector((0,0,-1)),1.)[0] for t in trees]
        hit=[u.z for u in roof if u is not None]
        raw.append((z-max(hit))*1000*UNIT if hit else np.nan)
    roof=np.array(raw);ok=np.isfinite(roof);v=roof[ok]
    NP[key+'vertical_mm']=roof
    def roofmet(v):
        return {'valid':int(len(v)),'min_mm':float(v.min()),'p50_mm':float(np.median(v)),'p95_mm':float(np.percentile(v,95)),'max_mm':float(v.max()),'above_1mm':int(sum(v>1)),'above_2mm':int(sum(v>2)),'below_surface':int(sum(v<0))} if len(v) else {'valid':0}
    data['root_vertical_above_roof_mm']=roofmet(v);data['root_roof_misses']=int(sum(~ok))
    data['vertical_by_region']={n:roofmet(roof[g&ok]) for n,g in groups.items()}
    B['fibers'][o.name]=data
    print('H0',o.name,data['all_roots'])
if a.compare:
    OLD=np.load(a.compare)
    deltas={}
    for idx,o in enumerate(fib):
        key='c'+str(idx)
        same=NP[key+'roots'].shape==OLD[key+'roots'].shape and np.max(np.abs(NP[key+'roots']-OLD[key+'roots']))<1e-8
        srmatch=NP[key+'shaftxyz'].shape==OLD[key+'shaftxyz'].shape and np.array_equal(NP[key+'shaftcv'], OLD[key+'shaftcv']) and np.max(np.abs(NP[key+'shaftxyz']-OLD[key+'shaftxyz']))<1e-8
        rec={'root_positions_unchanged':bool(same),'shaft_samples_unchanged':bool(srmatch)}
        if same:
            delta=NP[key+'dist']-OLD[key+'dist']
            rec['root_clearance_change']={'min_mm':float(np.min(delta)),'max_mm':float(np.max(delta)),'change_gt_1mm':int(np.sum(abs(delta)>1)),'change_gt_3mm':int(np.sum(abs(delta)>3))}
        if srmatch:
            delta=NP[key+'shaftdist']-OLD[key+'shaftdist']
            rec['shaft_clearance_change']={n:{'min_mm':float(np.min(delta[g])),'max_mm':float(np.max(delta[g])),'p95_abs_mm':float(np.percentile(abs(delta[g]),95)),'n':int(sum(g)),'change_gt_1mm':int(sum(abs(delta[g])>1))} for n,q in zip(['temporal','occipital','nape','other'],range(4)) if np.any(g:=NP[key+'shaftroi']==q)}
        deltas[o.name]=rec
    B['same_index_comparison']=deltas
np.savez_compressed(out/'probes.npz',**NP)
(out/'checks.json').write_text(json.dumps(B,ensure_ascii=False,indent=2))
if not a.render:print('COMPLETE measurements',source_hash);sys.exit(0)
# New temporary scene, no saved edits, only the explicitly compared skin/neck and scalp. Eyes,
# lashes, cosmetics and brows are excluded in both conditions. Use one immutable neutral light rig.
s=bpy.data.scenes.new('H0_isolation_unsaved')
s.render.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=32;s.cycles.seed=19;s.cycles.use_denoising=False;s.cycles.max_bounces=2
s.render.threads_mode='FIXED';s.render.threads=2
s.render.resolution_x=256;s.render.resolution_y=320;s.render.resolution_percentage=100
s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGBA';s.render.film_transparent=True
s.render.use_compositing=False;s.view_settings.view_transform='AgX';s.view_settings.exposure=0;s.view_settings.gamma=1
world=bpy.data.worlds.new('H0 neutral');world.use_nodes=True;world.node_tree.nodes.get('Background').inputs[0].default_value=(.24,.24,.24,1);world.node_tree.nodes.get('Background').inputs[1].default_value=.38;s.world=world
def diffuse(name,rgb):
    m=bpy.data.materials.new(name);m.use_nodes=True
    nd=m.node_tree.nodes.get('Principled BSDF');nd.inputs['Base Color'].default_value=rgb+(1,);nd.inputs['Roughness'].default_value=.85
    return m
mat=diffuse('Diagnostic clay',(.46,.46,.46));hm=diffuse('Diagnostic dark fibers',(.063,.048,.042))
def add(o,material):
    # Independent temporary object. DATA mesh material indices rebuilt in memory only, never saved.
    cp=o.copy();cp.data=o.data.copy();cp.hide_render=False;s.collection.objects.link(cp)
    cp.data.materials.clear();cp.data.materials.append(material)
    if cp.type=='MESH':
        for poly in cp.data.polygons:poly.material_index=0
    return cp
skin=[add(o,mat) for o in geo];hair=[add(o,hm) for o in fib[:2]]
def make(data,xyz,rot):
    ob=bpy.data.objects.new('H0 '+data.name,data);s.collection.objects.link(ob)
    ob.location=xyz;ob.rotation_euler=rot;return ob
for name,xyz,rot,energy,size in [
    ('key',(-.27978453,-.45567992,.33555558),(.98561221,0,-.57719219),16,.33),
    ('fill',(.27021548,-.30567992,.09555560),(1.31915843,0,.76721841),6,.37),
    ('rim',(.22021548,.23432009,.22555560),(.97683853,0,2.43933582),8,.28)]:
    dt=bpy.data.lights.new(name,'AREA');dt.energy=energy;dt.shape='DISK';dt.size=size;make(dt,xyz,rot)
cams=[('three-quarter-right',(.30311337,-.42763898,-.00444441),(math.pi*.5,0,.64577186)),('profile-right',(.50352275,-.02567990,-.00444441),(math.pi*.5,0,math.pi*.5))]
for name,xyz,rot in cams:
    cam=bpy.data.cameras.new(name);cam.lens=45;cam.sensor_width=36;cam.sensor_fit='AUTO';cam.clip_start=.01;s.camera=make(cam,(xyz[0],xyz[1]+.050,xyz[2]-.054),rot)
    for H in ['off','on']:
        for ob in hair:ob.hide_render=H=='off'
        s.render.filepath=str(out/(name+'__hair_'+H+'.png'));bpy.ops.render.render(scene=s.name,write_still=True)
print('COMPLETE',source_hash)
