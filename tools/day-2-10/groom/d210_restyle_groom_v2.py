"""Model-only static re-style of an isolated editable native scalp; no source media.

Public API: restyle_scalp(scene, prefix='D210', *, finish_material=False).
Preserves curve topology/radii/roots/first root-exit and other scene objects;
protects original scene by requiring an exclusively owned target object/data.
Call only on a duplicate scene. QA is segment-axis and sampled five-point
radius checks, not continuous swept-volume or deforming-hair proof.
"""
from __future__ import annotations
import hashlib, math
import numpy as np
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def sha(a): return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def smooth(a):
    a=np.clip(a,0.,1.); return a*a*(3.-2.*a)
def quant(a):
    return dict(zip(('min','p05','p50','p95','max'),map(float,np.quantile(a,[0,.05,.5,.95,1]))))

class Carrier:
    """Composite actual evaluated world triangle soup plus independent obstacles."""
    def __init__(self,objects):
        dg=bpy.context.evaluated_depsgraph_get(); verts=[]; faces=[]; self.marks={}
        for o in objects:
            ev=o.evaluated_get(dg);m=ev.to_mesh();m.calc_loop_triangles()
            v=np.array([tuple(ev.matrix_world@x.co)for x in m.vertices],dtype='<f8')
            f=np.array([tuple(x.vertices)for x in m.loop_triangles],dtype='<i4');ev.to_mesh_clear()
            self.marks[o.name]=sha(v.tobytes()+f.tobytes())
            faces.extend(tuple(int(i+len(verts))for i in t)for t in f);verts.extend(tuple(x)for x in v)
        self.tree=BVHTree.FromPolygons(verts,faces,all_triangles=True)
        vs=np.array(verts);self.lo=vs.min(0); self.hi=vs.max(0)
    def root(self,p):
        q,n,_,d=self.tree.find_nearest(Vector(p));return float((Vector(p)-q).dot(n)),float(d)
    def hit(self,A,B):
        A=Vector(A);delta=Vector(B)-A;ll=delta.length
        return ll>1e-10 and self.tree.ray_cast(A,delta/ll,ll)[0] is not None
    def under(self,A,B,r):
        A=Vector(A);B=Vector(B)
        return any(self.tree.find_nearest(A.lerp(B,t),float(r))[0] is not None for t in (0.,.25,.5,.75,1.))

def read_native(o):
    if o.type!='CURVES':raise TypeError('Editable Curves required')
    if (o.matrix_world.to_3x3().transposed()@o.matrix_world.to_3x3()).is_identity is False:raise ValueError('Expected unscaled static groom')
    if any(abs(float(o.matrix_world[i][j])-(1 if i==j else 0))>1e-7 for i in range(4)for j in range(4)):raise ValueError('Expected world-axis native controls')
    d=o.data;c=np.array([len(p.points)for p in d.curves],dtype='<i4')
    if len(c)==0 or np.any(c!=c[0])or c[0]<12:raise ValueError('Expected common native per-fiber control count >=12')
    Q=np.empty((len(d.points),3),dtype='<f4'); R=np.empty(len(Q),dtype='<f4')
    d.attributes['position'].data.foreach_get('vector',Q.ravel());d.attributes['radius'].data.foreach_get('value',R)
    return Q.reshape(-1,int(c[0]),3), R.reshape(-1,int(c[0])), c

def deformed_paths(Q,face,head):
    """Coherent lock families from actual model-root angular/depth parameters.
    Gentle compress/relax field, phase-varying C-waves and tapered endpoints;
    no uncorrelated strand jitter and no photo-derived coordinates.
    """
    W=float(face.hi[0]-face.lo[0]);xc=(face.hi[0]+face.lo[0])*.5;yc=(face.lo[1]+head.hi[1])*.5
    P=Q.astype(np.float64); root=P[:,0]; n,k,_=P.shape
    ang=np.arctan2(root[:,0]-xc,-(root[:,1]-yc));depth=np.clip((root[:,2]-P[:,0,2].min())/np.ptp(root[:,2]),0,1)
    side=np.where(root[:,0]>=xc,1.,-1.);front=1-smooth((np.abs(ang)-.85)/1.05)
    # Three nested angular scales give broad locks, then subtle subdivisions.
    # Root elevation makes neighboring subgroups flow with correlated variation.
    phase=7.5*ang+1.8*depth+.55*np.sin(2*ang+.9)
    coarse=3.3*ang+.9*depth+.37
    lock=np.sin(phase);sub=np.sin(1.73*phase+.8*depth)
    tang=np.column_stack((np.cos(ang),np.sin(ang),np.zeros(n)))
    radial=np.column_stack((np.sin(ang),-np.cos(ang),np.zeros(n)))
    t=np.linspace(0,1,k)[None,:]; arch=smooth((t-.075)/.17)*(1-smooth((t-.29)/.24))
    tail=smooth((t-.37)/.44); mid=smooth((t-.33)/.26)*(1-.4*smooth((t-.87)/.13))
    u=np.clip((t-.32)/.68,0,1)
    # Cap loft varies only millimetres, preserving exact rooted hairline at start.
    loft=.011*W*(.55*np.sin(coarse)+.45*lock)
    P+=radial[:,None,:]*(loft[:,None,None]*arch[:,:,None])
    P+=tang[:,None,:]*(W*.010*np.sin(2*phase)[:,None,None]*arch[:,:,None])
    # On the free lengths, pull adjacent guides into coherent groups without
    # narrowing all strands into ropes. Different broad families have different bends.
    compress=W*(-.045*np.sin(2*phase)-.014*sub)
    P+=tang[:,None,:]*(compress[:,None,None]*mid[:,:,None])
    bend=W*(.045+.027*(.5+.5*lock));phase_wave=coarse*.82+.31*sub
    wave=np.sin(4.7*u+phase_wave[:,None])-np.sin(phase_wave[:,None])
    P+=radial[:,None,:]*(bend[:,None,None]*wave[:,:,None]*mid[:,:,None])
    P+=radial[:,None,:]*(W*.020*(.65*lock+.35*sub)[:,None,None]*mid[:,:,None])
    drift=W*(.031*np.sin(coarse)+.018*sub)
    P+=tang[:,None,:]*(drift[:,None,None]*tail[:,:,None])
    # Varied coherent ends: upper/outer over-layers a little shorter, back lengths
    # predominantly long. Smooth taper across last half avoids kinks or blunt rows.
    end_dz=W*(.065+.105*(.5+.5*np.sin(coarse+.7*lock))+.085*front*(1-depth)-.065*np.cos(phase)+.125*front*smooth((depth-.30)/.58)*(.5+.5*np.sin(phase+.9)))
    P[:,:,2]+=end_dz[:,None]*smooth((t-.47)/.53)
    # Keep frontal mid-length away from gaze: soft outward adjustment only after cap.
    P[:,:,0]+=side[:,None]*front[:,None]*W*.012*mid
    P[:,:2]=Q[:,:2] # byte-identical root & exit anchor
    tone=.50+.24*np.sin(coarse+.8)+.11*lock+.055*sub
    return P.astype('<f4'), np.clip(tone,.08,.92).astype('<f4'), W


def strand_contacts(P,R,carrier):
    """Distal polyline and 5 sampled capsule margins near carrier; first exit separate."""
    count=len(P); rr=np.maximum(R[:-1],R[1:]);lo=np.minimum(P[1:],P[:-1])-rr[:,None];hi=np.maximum(P[1:],P[:-1])+rr[:,None]
    ids=np.flatnonzero(np.all((lo<=carrier.hi)&(hi>=carrier.lo),axis=1)); axis=[];under=[]
    for j in ids:
        if not j:continue
        A,B=P[j],P[j+1]
        if carrier.hit(A,B):axis.append(int(j))
        if carrier.under(A,B,rr[j]):under.append(int(j))
    return axis,under


def material_finish(o, tone, prefix):
    """Optional illustrative pigment variation on coherent lock domain, not a photo color fit."""
    d=o.data
    if len(d.materials)!=1 or not d.materials[0] or not d.materials[0].use_nodes:raise ValueError('Expected one native scalp shader')
    mat=d.materials[0].copy();mat.name=prefix+' | Dimensional strand pigment'; d.materials[0]=mat
    nt=mat.node_tree;hair=next(n for n in nt.nodes if n.bl_idname=='ShaderNodeBsdfHairPrincipled');info=next(n for n in nt.nodes if n.bl_idname=='ShaderNodeHairInfo');ramp=next(n for n in nt.nodes if n.bl_idname=='ShaderNodeValToRGB')
    att=d.attributes.get('d210_lock_tone')or d.attributes.new('d210_lock_tone','FLOAT','CURVE');att.data.foreach_set('value',tone)
    attr=nt.nodes.new('ShaderNodeAttribute');attr.attribute_name='d210_lock_tone';attr.label='Model-only coherent lock family'
    blend=nt.nodes.new('ShaderNodeMixRGB');blend.label='Mostly coherent pigment + fine individual variation';blend.inputs[0].default_value=.28
    nt.links.new(attr.outputs['Fac'],blend.inputs[1]);nt.links.new(info.outputs['Random'],blend.inputs[2]);nt.links.new(blend.outputs['Color'],ramp.inputs[0])
    # Reduce the washed-out brightest family, retain warm/neutral differences.
    ramp.color_ramp.elements[0].color=(.047,.036,.028,1)
    ramp.color_ramp.elements[-1].color=(.157,.117,.084,1)
    mid=ramp.color_ramp.elements.new(.57);mid.color=(.093,.068,.048,1)
    for key,value in (('Roughness',.42),('Radial Roughness',.49),('Coat',.07)):
        if key in hair.inputs:hair.inputs[key].default_value=value
    mat.diffuse_color=(.15,.105,.074,1)
    return mat.name


def projected_eye_samples(Q,R,scene,prefix):
    """Approximate projected hair-only coverage of actual iris mesh vertices,
    including positive ray depth ordering. Not optical aperture/visibility proof."""
    dg=bpy.context.evaluated_depsgraph_get(); candidates=[]
    for side in 'RL':
        obj=scene.objects[prefix+' | Iris diaphragm '+side];ev=obj.evaluated_get(dg);m=ev.to_mesh()
        v=np.array([tuple(ev.matrix_world@x.co)for x in m.vertices]);ev.to_mesh_clear();candidates.append((side,v))
    A=Q[:,:-1].reshape(-1,3); B=Q[:,1:].reshape(-1,3);rr=np.maximum(R[:,:-1],R[:,1:]).ravel()
    result={}
    for az in (0,-35,35):
        a=math.radians(az);d=np.array([math.sin(a),-math.cos(a),0.]);x=np.array([math.cos(a),math.sin(a),0.]);basis=np.array([x,[0,0,1],d]).T
        AA=A@basis;BB=B@basis
        for side,vertices in candidates:
            vv=vertices@basis;lo=vv.min(0);hi=vv.max(0);ii=np.flatnonzero(np.all((np.minimum(AA[:,:2],BB[:,:2])-rr[:,None]<=hi[:2])&(np.maximum(AA[:,:2],BB[:,:2])+rr[:,None]>=lo[:2]),axis=1)&(np.maximum(AA[:,2],BB[:,2])>=lo[2]));
            U=AA[ii];V=BB[ii];w=V[:,:2]-U[:,:2]; denom=np.maximum(np.sum(w*w,axis=1),1e-16); covered=0
            for p in vv:
                t=np.clip(np.sum((p[:2]-U[:,:2])*w,axis=1)/denom,0,1); proj=U+t[:,None]*(V-U)
                covered+=int(np.any((np.linalg.norm(proj[:,:2]-p[:2],axis=1)<=rr[ii])&(proj[:,2]>p[2])))
            result[f'{az:+d}/{side}']={'vertices':len(vv),'covered_hair_only':covered,'candidate_segments':int(len(ii))}
    return result


def restyle_scalp(scene,prefix='D210',*,finish_material=True):
    if not scene.name.startswith('16 |'):raise ValueError('Target must be explicitly isolated Scene 16')
    bpy.context.window.scene=scene;bpy.context.view_layer.update()
    obj=scene.objects[prefix+' | Scalp • strand groom']
    if len(obj.users_scene)!=1 or obj.data.users!=1:raise ValueError('Scalp object and data must be exclusive to target scene')
    if obj.modifiers or obj.parent or obj.animation_data:raise ValueError('Static root contract violated')
    get=lambda label:scene.objects[prefix+' | '+label]
    face=Carrier([get('FaceFit and folded lid margins')]);head=Carrier([get('Cranial vault and cervical support')]);skin=Carrier([get('FaceFit and folded lid margins'),get('Cranial vault and cervical support')]);
    obstacles=Carrier([get(n)for n in ('FaceFit and folded lid margins','Cranial vault and cervical support','External pinna R','External pinna L','Bust underside closure')]+[get(n+' '+s)for n in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle')for s in 'RL'])
    Q,R,counts=read_native(obj);P,tone,W=deformed_paths(Q,face,head)
    n=len(P); old_positions=sha(Q);roots=sha(Q[:,0]);bad_before=[];bad_after=[];reverted=0;attenuated=0;strengths=[];root_signed=[];lost_exit=[];contact_baseline=[]
    # Bounded local attenuation: never delete, detach or move a root. If baseline
    # had a sampled defect, report separately rather than weakening the gate.
    for i in range(n):
        if i%2500==0:print('RESTYLE_CONTACT',i,'/',n,flush=True)
        root_signed.append(skin.root(Q[i,0])[0]);first=skin.hit(Q[i,0],Q[i,1]);
        if not first:lost_exit.append(i)
        old_axis,old_under=strand_contacts(Q[i],R[i],obstacles)
        if old_axis or old_under:bad_before.append([i,old_axis,old_under])
        delta=P[i]-Q[i];weight=1.
        axis,under=strand_contacts(P[i],R[i],obstacles)
        if axis or under:
            for weight in (.65,.30,0.):
                alt=Q[i]+weight*delta; axis,under=strand_contacts(alt,R[i],obstacles)
                P[i]=alt
                if not axis and not under:break
            if weight==0:reverted+=1
            else:attenuated+=1
        strengths.append(weight)
        if axis or under:bad_after.append([i,axis,under])
    assert sha(P[:,0])==roots and np.array_equal(P[:,:2],Q[:,:2]);assert np.array_equal(counts,np.array([len(c.points)for c in obj.data.curves]))
    clearance={'baseline':{'strands_with_distal_axis':sum(bool(v[1])for v in bad_before),'strands_with_under_radius':sum(bool(v[2])for v in bad_before),'examples':bad_before[:20]},'candidate':{'strands_with_distal_axis':sum(bool(v[1])for v in bad_after),'strands_with_under_radius':sum(bool(v[2])for v in bad_after),'examples':bad_after[:20]}}
    old_occ=projected_eye_samples(Q,R,scene,prefix);new_occ=projected_eye_samples(P,R,scene,prefix)
    old_bad={(v[0],j)for v in bad_before for j in v[2]}; new_bad={(v[0],j)for v in bad_after for j in v[2]}
    axis_new={(v[0],j)for v in bad_after for j in v[1]};axis_old={(v[0],j)for v in bad_before for j in v[1]}
    if axis_new or (new_bad-old_bad) or lost_exit or max(root_signed)>.00010 or any(new_occ[k]['covered_hair_only']>old_occ[k]['covered_hair_only']for k in old_occ): decision='HOLD'
    else:decision='STATIC_PASS_WITH_BASELINE_LIMIT' if new_bad else 'STATIC_PASS'
    lengths=lambda q:np.linalg.norm(np.diff(q,axis=1),axis=2).sum(axis=1)*1000
    movement=np.linalg.norm(P-Q,axis=2)*1000
    result={'decision':decision,'curves':n,'points':int(P.size//3),'roots_exact':True,'root_exit_anchor_exact':True,'input_position_sha256':old_positions,'new_position_sha256':sha(P),'root_sha256':roots,'radius_sha256':sha(R),'lengths_sha256':sha(counts),'curve_length_mm':{'baseline':quant(lengths(Q)),'candidate':quant(lengths(P))},'endpoint_height_mm':{'baseline':quant(Q[:,-1,2]*1000),'candidate':quant(P[:,-1,2]*1000)},'control_movement_mm':quant(movement),'root_signed_mm':quant(np.array(root_signed)*1000),'missing_first_exit':lost_exit[:30],'attenuated_curves':attenuated,'reverted_curves':reverted,'contact':clearance,'new_under_radius_segments':len(new_bad-old_bad),'new_axis_segments':len(axis_new-axis_old),'projected_hair_only_iris_vertices':{'baseline':old_occ,'candidate':new_occ},'carrier_mesh_hashes':obstacles.marks,'method':'Full native distal segment-axis and five-point max-endpoint-radius clearance on actual evaluated composite meshes. First root-exit anchor is intentional. Projected iris-vertex hair-only overlap for +/-35 and front. Not continuous swept surfaces or deformation.'}
    if decision=='HOLD':return result
    obj.data.attributes['position'].data.foreach_set('vector',P.ravel());obj.data.update_tag();
    if finish_material:result['material']=material_finish(obj,tone,prefix)
    return result
