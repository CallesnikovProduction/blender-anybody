"""Rebind a frozen native scalp to a topologically identical revised cranial support.
Requires explicit old groom file and new anatomy file. A standalone diagnostic scene is
written in agent output, without touching the historical objects or original assets.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform
sys.path.insert(0,str(Path(__file__).resolve().parent))
from d29_native_groom import Surface,keep_out,picks,smooth,statistics
from reroute_ear_clearance import reroute_ears
p=argparse.ArgumentParser()
p.add_argument('--scene',required=True);p.add_argument('--new-carrier',type=Path,required=True)
p.add_argument('--expected-groom-sha',required=True);p.add_argument('--expected-carrier-sha',required=True)
p.add_argument('--out',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--npz',type=Path,required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
here=Path(__file__).resolve().parent;out=a.out.resolve();report=a.report.resolve()
destinations=(out,report,a.npz.resolve())
if len(set(destinations))!=3 or any(x.exists() for x in destinations):raise ValueError('Pass three different new diagnostic output paths.')
if a.npz.suffix!='.npz' or out.suffix!='.blend' or report.suffix!='.json':raise ValueError('Expected explicit .blend/.json/.npz outputs.')
sha=lambda q:hashlib.sha256(q.read_bytes()).hexdigest()
origin=Path(bpy.data.filepath).resolve()
assert sha(origin)==a.expected_groom_sha and sha(a.new_carrier)==a.expected_carrier_sha
src=bpy.data.scenes[a.scene];bpy.context.window.scene=src;bpy.context.view_layer.update()
names=['D29 | FaceFit and folded lid margins','D29 | Cranial vault and cervical support','D29 | External pinna R','D29 | External pinna L']
def tri_pack(o):
 d=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=d.to_mesh();m.calc_loop_triangles()
 V=np.array([tuple(d.matrix_world@v.co)for v in m.vertices],dtype='<f8')
 F=np.array([tuple(t.vertices)for t in m.loop_triangles],dtype='<i4');d.to_mesh_clear()
 return V,F
def mesh_hash(vf):return hashlib.sha256(vf[0].tobytes()+vf[1].tobytes()).hexdigest()
old_objects={n:src.objects[n]for n in names};B={n:tri_pack(o)for n,o in old_objects.items()}
with bpy.data.libraries.load(str(a.new_carrier),link=False) as (s,d):
 assert set(names)<=set(s.objects)
 d.objects=list(names)
new_objects=dict(zip(names,d.objects))
stage=bpy.data.scenes.new('D29 posterior scalp rebind — isolated diagnostic')
stage.unit_settings.scale_length=src.unit_settings.scale_length
stage.world=src.world
for o in new_objects.values():stage.collection.objects.link(o)
for o in src.objects:
 if o.name in names or o.name=='D29 | Scalp • strand groom':continue
 if not o.hide_render:stage.collection.objects.link(o)
bpy.context.window.scene=stage;bpy.context.view_layer.update()
T={n:tri_pack(o)for n,o in new_objects.items()}
face_name,cap_name,*ears=names
assert mesh_hash(B[face_name])==mesh_hash(T[face_name]),'face changed; rebind not authorized'
# Ear relief differs by explicit caller authorization; post-reroute uses exactly its new meshes.
for n in ears:
 assert len(B[n][0])==len(T[n][0]) and np.array_equal(B[n][1],T[n][1]),'undeclared pinna topology change'
stage.camera=src.camera
oldV,F=B[cap_name];newV,N=T[cap_name]
assert len(oldV)==len(newV) and np.array_equal(F,N), 'topology/winding changed; cannot transfer'
width=np.ptp(B[face_name][0][:,0]);unit=stage.unit_settings.scale_length*1000
changed=np.linalg.norm(newV-oldV,axis=1)
maxdelta=float(np.max(changed))
assert maxdelta<width*.16,'excessive change for local rebind'
tree=lambda d:BVHTree.FromPolygons([Vector(v) for v in d[0]],d[1].tolist(),all_triangles=True)
bcap,bface=tree(B[cap_name]),tree(B[face_name])
obstacles=Surface([new_objects[n]for n in names])
root_surface=Surface([new_objects[face_name],new_objects[cap_name]])
def oldhit(p):
    hits=[(*bcap.find_nearest(p),True),(*bface.find_nearest(p),False)]
    return min(hits,key=lambda h:h[3])
def transfer(p,root=False,fade=1):
    q,normal,idx,distance,on_cap=oldhit(p)
    if not on_cap or not np.any(changed[F[idx]]>1e-9):return p.copy()
    old_tri=[Vector(x)for x in oldV[F[idx]]];new_tri=[Vector(x)for x in newV[F[idx]]]
    mapped=barycentric_transform(q,*old_tri,*new_tri)
    nn=(new_tri[1]-new_tri[0]).cross(new_tri[2]-new_tri[0]).normalized()
    if nn.dot(normal)<0:nn=-nn
    relative=p-q
    shift=mapped-q+(nn-normal)*relative.dot(normal)
    if root:return p+shift
    # Local cap field, faded after the initial scalp arch. Tangent lengths and free ends survive.
    distance_weight=1-smooth(max(0,(distance-width*.075)/(width*.16)))
    return p+shift*(distance_weight*fade)
orig=src.objects['D29 | Scalp • strand groom'];d=orig.data
V=np.empty(len(d.points)*3,dtype='<f4');R=np.empty(len(d.points),dtype='<f4')
d.attributes['position'].data.foreach_get('vector',V);d.attributes['radius'].data.foreach_get('value',R)
P=V.reshape(-1,3)
assert np.max(abs(np.array(orig.matrix_world)-np.eye(4)))<1e-8
C=np.asarray([len(c.points)for c in d.curves]);ends=np.cumsum(C);starts=np.r_[0,ends[:-1]]
Q=np.empty_like(P);bad=[];floatry=[];buried=[];roots=[];moves=[];midclear=[];corrected=0;root_owner_changed=0;exit_missing=[]
for i,(l,h) in enumerate(zip(starts,ends)):
    if i%3500==0:print('REBIND_PROGRESS',i,'/',len(starts),flush=True)
    old=[Vector(x)for x in P[l:h]]
    arc=np.r_[0.,np.cumsum([(q-p).length for p,q in zip(old,old[1:])])]
    fin=arc[min(len(arc)-1,16)];start=arc[min(len(arc)-1,6)]
    migrated=[]
    for j,o in enumerate(old):
        fade=1. if j==0 else (1-smooth((arc[j]-start)/max(1e-8,fin-start)))
        nx=transfer(o,root=j==0,fade=fade)
        if j>0 and fade>0:
            nx=keep_out(obstacles,nx,width*.0055)
        migrated.append(nx)
    contacts=picks(obstacles,migrated,0);distal=[k for k in contacts if k>0]
    if distal:
        for _ in range(3):
            for k in distal:
                for j in (k,k+1):
                    if j>0 and arc[j]<fin+width*.07:migrated[j]=keep_out(obstacles,migrated[j],width*.020)
            contacts=picks(obstacles,migrated,0);distal=[k for k in contacts if k>0]
            if not distal:break
        corrected+=1
    if not contacts or contacts[0]!=0:exit_missing.append(i)
    for k in distal:bad.append([i,k])
    q=migrated[0];s,distance,p0,n=root_surface.signed(q);roots.append(s);moves.append((q-old[0]).length)
    if s>.00010:floatry.append(i)
    if s<-.001:buried.append(i)
    for k,(u,v) in enumerate(zip(migrated,migrated[1:])):
        if k==0 or i%4:continue
        gp=obstacles.nearest((u+v)*.5)[3]
        min_radius=float((R[l+k]+R[l+k+1])*.5)
        if gp<min_radius:midclear.append([i,k])
    Q[l:h]=np.asarray([tuple(x)for x in migrated],dtype='<f4')
# Freeze the mapped positions in a new native object, then address the explicit revised ears.
new_obj=orig.copy();new_obj.data=orig.data.copy();new_obj.name='D29 | Scalp • posterior rebound trial';stage.collection.objects.link(new_obj)
new_obj.data.attributes['position'].data.foreach_set('vector',Q.reshape(-1))
ear_result=reroute_ears(stage,new_obj.name,new_objects[face_name].name,new_objects[cap_name].name,tuple(new_objects[n].name for n in ears))
new_obj.data.attributes['position'].data.foreach_get('vector',Q.reshape(-1))
print('POST_EAR_RESULT',ear_result['decision'],ear_result['affected_curves'],flush=True)
final_cross=[];final_root_out=[];final_root_deep=[];final_exit=[];final_margin=[];final_signed=[]
for i,(l,h) in enumerate(zip(starts,ends)):
    if i%3500==0:print('FINAL_CONTACT_PROGRESS',i,'/',len(starts),flush=True)
    strand=[Vector(v)for v in Q[l:h]]
    ck=picks(obstacles,strand,0)
    if not ck or ck[0]!=0:final_exit.append(i)
    final_cross.extend([[i,z]for z in ck if z>0])
    sign,di,_,_=root_surface.signed(strand[0]);final_signed.append(sign)
    if sign>.00010:final_root_out.append(i)
    if sign<-.001:final_root_deep.append(i)
    if i%4==0:
        for j,(u,v) in enumerate(zip(strand,strand[1:])):
            if j and obstacles.nearest((u+v)*.5)[3]<float((R[l+j]+R[l+j+1])*.5):final_margin.append([i,j])
result={'parent_groom_sha256':sha(origin),'carrier_sha256':sha(a.new_carrier),
        'mesh_hashes':{n:{'old':mesh_hash(B[n]),'new':mesh_hash(T[n])}for n in names},
        'mesh_displacement_max_mm':maxdelta*unit,'curve_count':len(starts),'point_count':len(P),
        'moved_root_gt_0_01mm':int(sum(np.asarray(moves)*unit>.01)),
        'max_root_move_mm':float(max(moves)*unit),'signed_root_mm':statistics(np.asarray(final_signed)*unit),
        'floating_root_over_0_10mm':final_root_out,'buried_root_over_1mm':final_root_deep,
        'first_root_exit_missing':final_exit,'distal_crossings':final_cross,'midpoint_under_fiber_radius_sample':final_margin,
        'pre_ear_distal_contacts':len(bad),'pre_ear_local_path_corrections':corrected,'ear_reroute':ear_result,
        'centerline_count_checked':len(starts),'candidate_position_sha':hashlib.sha256(Q.tobytes()).hexdigest(),'unchanged_radius_sha':hashlib.sha256(R.tobytes()).hexdigest(),
        'decision':'HOLD' if final_cross or final_exit or final_root_out or final_root_deep or final_margin or ear_result['decision']!='EAR_CLEARANCE_PASSED' else 'TECHNICALLY_SEATED',
        'method':'Local barycentric displacement of same indexed mesh, normal-inset transfer at roots; fade after cap arch. Then exact new relief-ear reroute. Full post segment-axis and sampled physical margins, no photo coordinates, no animation/spline proof.',
        'diagnostic_scene':stage.name,'diagnostic_object':new_obj.name,'lengths_sha256':hashlib.sha256(np.asarray(C,dtype='<i4').tobytes()).hexdigest()}
# Synthetic native arrays alone, in the exact requested private schema.
if result['decision']=='TECHNICALLY_SEATED':
 np.savez_compressed(str(a.npz.resolve()),Scalp_positions=Q.astype('<f4'),Scalp_radii=R.astype('<f4'),Scalp_lengths=np.asarray(C,dtype='<i4'))
 result['private_npz_sha256']=sha(a.npz.resolve())
new_obj['parent_groom_sha256']=result['parent_groom_sha256'];new_obj['native_carrier_sha256']=result['carrier_sha256'];new_obj['placement_gate']=result['decision']
bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True)
result['diagnostic_blend_sha256']=sha(out)
report.write_text(json.dumps(result,ensure_ascii=False,indent=2))
print('REBIND_COMPLETE',result['decision'],out)
