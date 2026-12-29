"""Native, editable static groom on the declared evaluated skin. No reference files are required.

Import build_groom(scene, face_name, support_name, optical_names=None, ear_names=(),
                  seed=2901, hair_count=14000, prefix="D29") in the desired scene only.
Output collections are separate; never alters or removes historical objects or material slots.
All generic dimensions are fractions of measured head width, not photo-derived landmarks.
"""
from __future__ import annotations
import argparse, hashlib, json, math, random, sys
from pathlib import Path
from collections import Counter
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

class Surface:
    def __init__(self,objects):
        dg=bpy.context.evaluated_depsgraph_get();self.entries=[]
        for obj in objects:
            ob=obj.evaluated_get(dg);m=ob.to_mesh();v=[ob.matrix_world@x.co for x in m.vertices]
            f=[tuple(p.vertices) for p in m.polygons]
            q=BVHTree.FromPolygons(v,f);ob.to_mesh_clear()
            self.entries.append((obj.name,q,np.array([tuple(x) for x in v])))
    def nearest(self,p):
        vals=[(*t.find_nearest(p),name)for name,t,_ in self.entries]
        return min((x for x in vals if x[0] is not None),key=lambda z:z[3])
    def ray(self,p,d,length=1):
        vals=[(*t.ray_cast(p,d,length),name)for name,t,_ in self.entries]
        return min((x for x in vals if x[0] is not None),key=lambda z:z[3],default=None)
    def collision(self,a,b):
        v=b-a;length=v.length
        return None if length<1e-10 else self.ray(a,v/length,length)
    def bounds(self):
        p=np.vstack([e[2]for e in self.entries]);return p.min(axis=0),p.max(axis=0)
    def signed(self,p):
        a,n,i,d,_=self.nearest(p);return float((p-a).dot(n)),float(d),a,n

def smooth(x):
    x=min(1.,max(0.,x));return x*x*(3-2*x)
def clamp(x,a,b):return max(a,min(b,x))
def statistics(values):
    q=np.array(values)
    return dict(zip(('min','p50','p95','max'),map(float,np.quantile(q,[0,.5,.95,1])))) if len(q) else {}
def mm(x,U):return x*1000*U

def ray_root(surface,center,th,phi):
    d=Vector((math.sin(th)*math.sin(phi),-math.sin(th)*math.cos(phi),math.cos(th))).normalized()
    hit=surface.ray(center,d,1)
    if hit is None:return None
    p,n,idx,dist,owner=hit
    if n.dot(d)<0:n=-n
    return (p,n,d,owner)
def keep_out(surface,p,gap):
    # The local surface normal is a directional diagnostic, not a global inside test.
    # Relevant candidate geometry is the stitched face/support envelope; thick tails avoid it.
    for _ in range(3):
        s,dist,near,n=surface.signed(p)
        if s>=gap or (dist>gap*3 and s>0):break
        p=near+n*gap
    return p
def picks(surface,pos,gap):
    return [i for i,(a,b) in enumerate(zip(pos,pos[1:]))if surface.collision(a,b) is not None]

def scalp_paths(surface, obstacles, face_surface, rng, total, width):
    # Generic scalp center/limits estimated from evaluated face extents; not a mesh-index or photo landmark.
    fmin,fmax=face_surface.bounds();smin,smax=surface.bounds()
    xc=(fmin[0]+fmax[0])*.5
    center=Vector((xc,(fmin[1]+smax[1])*.5,fmax[2]-.30*width))
    paths=[];radii=[];roofs=[];lengths=[];root_sectors=Counter();reject=Counter()
    golden=math.pi*(3-math.sqrt(5));cap_n=9;tail_n=17
    def theta_limit(phi):
        # Front is higher; temple and nape descend naturally. Smooth boundaries between.
        a=abs(phi)/math.pi
        return 1.06 + .50*smooth(a/.62)+.27*smooth((a-.54)/.46)
    attempts=0;max_attempts=total*3
    while len(paths)<total and attempts<max_attempts:
        attempts+=1
        if attempts%2000==0:print('SCALP_PROGRESS',len(paths),'accepted of',attempts,'draws',flush=True)
        phi=((attempts*golden + rng.uniform(-.008,.008))%(math.tau))-math.pi
        th=math.acos(1-rng.random()*1.30)
        if th>theta_limit(phi)+rng.uniform(-.022,.017):continue
        root=ray_root(surface,center,th,phi)
        if root is None:reject['root_missing']+=1;continue
        p,n,d,_=root
        if p.z < fmax[2]-.70*width:reject['below_hairline']+=1;continue
        # Narrow, realistic irregular part: preserve the hairline rather than drill a wide bald strip.
        if abs(p.x-xc)<.004*width and th<1.15 and rng.random()<.85:continue
        side=1 if p.x>=xc else -1;aphi=abs(phi)
        # Broad azimuth distribution: front curtains move lateral, rear fibers fan over the whole back.
        if aphi<.65:target_abs=1.07+.30*smooth(aphi/.65)
        elif aphi<1.85:target_abs=1.37+.52*smooth((aphi-.65)/1.20)
        else:target_abs=1.89+1.23*smooth((aphi-1.85)/(math.pi-1.85))
        target_abs=clamp(target_abs+rng.uniform(-.065,.065),.90,math.pi-.006)
        target_phi=side*target_abs
        phi_curve=lambda t:phi+(target_phi-phi)*smooth(min(1,t*1.18))
        exit_theta=max(th+.10,1.53+.31*smooth(aphi/math.pi))
        group=int((aphi/math.pi)*13); sign=side
        clump_wave=math.sin(group*1.77+side*.3)
        # Individual variation is smooth and small, coherent by neighboring lock.
        lift=width*(.048+.044*(.5+.5*clump_wave)+rng.uniform(.006,.035))
        depth_layer=clamp(th/theta_limit(phi),0.,1.)
        arc=[p-n*(width*.00145)]
        failed=False
        for i in range(1,cap_n+1):
            u=i/cap_n;progress=.17*u+.83*u*u;theta=th+(exit_theta-th)*progress
            curr=ray_root(surface,center,theta,phi_curve(u))
            if curr is None:failed=True;break
            q,no,di,_=curr
            loft=width*.0009+lift*(smooth(u*.90)*.61+.36*smooth(u*3.0))
            if i==1:loft=max(loft,width*.013)
            new=q+di*loft
            new=keep_out(obstacles,new,width*.004)
            arc.append(new)
        if failed:reject['cap_ray_missing']+=1;continue
        p0=arc[-1];p1=arc[-2]
        d0=(p0-p1).normalized()
        # Front locks frame the face; posterior locks stay behind shoulders.
        frontness=1-smooth((aphi-1.25)/.82)
        # Curtains fan continuously across the X/Y footprint rather than converging to a fixed edge point.
        # Multiple depth layers preserve near-front, outer-side, underneath and posterior lock bundles.
        lon=aphi/math.pi
        final_z=smin[2]-width*(.34+.17*rng.random()) + width*(.055*math.sin(group*.65)+.04*(depth_layer-.5))
        front_spread=.37+.32*smooth(aphi/1.56)+.12*(depth_layer-.5)+.045*clump_wave
        back_spread=.78*math.sin(aphi)+.06*(1-depth_layer)*math.sin(aphi)
        outward=frontness*front_spread+(1-frontness)*back_spread
        final_x=xc+side*width*(outward+rng.uniform(-.026,.025))
        front_y=fmin[1]-width*.015+width*(.23*smooth(aphi/1.60)+.11*(depth_layer-.5)+.045*clump_wave)
        back_y=smax[1]+width*(.025+.08*depth_layer+.018*clump_wave)
        final_y=front_y*frontness+back_y*(1-frontness)
        # Intermediate side locks clear the lateral shoulder, front and rear fans spread wide.
        side_weight=math.sin(math.pi*clamp((aphi-1.02)/1.10,0,1))
        final_x+=side*width*.19*side_weight
        final_y+=width*rng.uniform(-.019,.019)
        goal=Vector((final_x,final_y,final_z))
        bend=Vector((side*width*(.025+.04*clump_wave),width*(.02*frontness),-width*.22))
        P1=p0+d0*width*.18+bend*.35
        P2=goal+Vector((-side*width*.024,-width*.018,width*.55))
        for i in range(1,tail_n+1):
            t=i/tail_n
            q=(1-t)**3*p0+3*(1-t)**2*t*P1+3*(1-t)*t*t*P2+t*t*t*goal
            # Broad straight locks with a subtle long wave, not sinusoidal spaghetti.
            env=math.sin(math.pi*t)
            q.x+=side*width*(.010+.013*(.5+.5*clump_wave))*math.sin(2.9*t+group*.77)*env
            q.y+=width*.010*math.sin(4.0*t+group*.55)*env
            q=keep_out(obstacles,q,width*.008)
            arc.append(q)
        # Direct segment test against scalp plus ears/body. Only the planned first root exit may intersect.
        collisions=picks(obstacles,arc,0)
        if not collisions or collisions[0]>0:
            reject['no_initial_exit']+=1;continue
        distal=[i for i in collisions if i>=1]
        # Small local outward correction; never excise a collision through styling material.
        if distal:
            for _ in range(2):
                for i in distal:
                    for k in (i,i+1):
                        if k>0:arc[k]=keep_out(obstacles,arc[k],width*.019)
                collisions=picks(obstacles,arc,0);distal=[i for i in collisions if i>=1]
                if not distal:break
        if distal:reject['distal_collision']+=1;continue
        near=obstacles.signed(arc[0]);roofs.append(near[0])
        lengths.append(sum((b-a).length for a,b in zip(arc,arc[1:])))
        root_sectors[('front' if aphi<.70 else 'temple' if aphi<1.7 else 'back')+(' L' if side>0 else ' R')]+=1
        radius=width*rng.uniform(.00035,.00049)
        # Taper at tips, tiny lift of thickness at root with continuous shaft.
        radii.append([max(width*.000016,radius*(.94+.06*math.sin(math.pi*i/(len(arc)-1)))*(1-smooth(max(0,(i/(len(arc)-1)-.73)/.27))*.91))for i in range(len(arc))])
        paths.append(arc)
    return paths,radii,{'roots_requested':total,'roots_accepted':len(paths),'attempts':attempts,'rejected':dict(reject),'region_counts':dict(root_sectors),
                         'root_signed_world':statistics(roofs),'arc_lengths_world':statistics(lengths),'centerline_distal_crosses':0}

def lash_paths(skin,optics,face_surface,rng,width,dense=False):
    # Find the real projected lid boundary by ray query, not approximate historical eye outlines.
    paths=[];radii=[];meta={};reject=Counter()
    unit=width/.155
    eps=.00003*unit
    for side,structure in optics.items():
        sc,oc=structure;lo,hi=sc.bounds()
        xmin,xmax=float(lo[0]),float(hi[0]);zmin,zmax=float(lo[2]),float(hi[2])
        zcenter=(zmin+zmax)*.5
        def ray(x,z,tr):
            return tr.ray(Vector((x,-.55,z)),Vector((0,1,0)),1.)
        def visible(x,z):
            a=ray(x,z,skin);b=ray(x,z,oc)
            return b is not None and (a is None or b[3]<a[3]-eps)
        # Preliminary validated span of the actual aperture, not the closed ball.
        columns=[]
        for x in np.linspace(xmin,xmax,141):
            zs=np.linspace(zmin,zmax,75);inside=[i for i,z in enumerate(zs)if visible(float(x),float(z))]
            if len(inside)>=4:columns.append(float(x))
        if len(columns)<7:
            meta[side]={'status':'NO_APERTURE'};continue
        lo_x,hi_x=min(columns),max(columns)
        def limits(x):
            zs=np.linspace(zmin,zmax,83);inside=[i for i,z in enumerate(zs)if visible(float(x),float(z))]
            if len(inside)<2:return None
            a,b=min(inside),max(inside)
            if a==0 or b==len(zs)-1:return None
            lower0,lower1=zs[a-1],zs[a];upper0,upper1=zs[b],zs[b+1]
            for _ in range(7):
                mid=(lower0+lower1)*.5
                if visible(x,mid):lower1=mid
                else:lower0=mid
                mid=(upper0+upper1)*.5
                if visible(x,mid):upper0=mid
                else:upper1=mid
            return (float(lower0),float(upper1))
        for band,s,N in [('upper',1,98 if dense else 58),('lower',-1,21)]:
            kept=0;root_depth=[];clearance=[];lvals=[];roots_rejected=0
            for i in range(N):
                # A slight stratified jitter and exterior fan; no photographic placement.
                t=(i+.5+rng.uniform(-.26,.26))/N;t=.075+.85*t
                x=lo_x+(hi_x-lo_x)*t;edge=limits(x)
                if edge is None:roots_rejected+=1;continue
                anchor_z=edge[1] if s>0 else edge[0]
                # Side sign controls direction away from nose; upper lengths grow toward outer canthus.
                outer= t if side=='L' else 1-t
                root=None
                for offset0 in (.20,.28,.42,.56,.70):
                    offset=offset0+(.16*(i%2) if dense and s>0 else 0.)
                    z=anchor_z+s*.001*offset*unit
                    h=ray(x,z,skin);e=ray(x,z,oc)
                    if h is not None and (e is None or h[3]<e[3]-eps) and oc.nearest(h[0])[3]>.00018*unit:root=h;break
                if root is None:roots_rejected+=1;continue
                p,no,_,_,_=root
                if no.y>0:no=-no
                length=unit*(.0037+.0029*outer+.0007*math.sin(math.pi*t)) if s>0 else unit*(.0017+.00115*math.sin(math.pi*t))
                length*=rng.uniform(.80,1.20) if dense and s>0 else rng.uniform(.77,1.18)
                fan=(1 if side=='L' else -1)*unit*(.00035+.0020*outer if s>0 else .0003+.0007*outer)
                base=p-no*(.00011*unit)
                arc=[base]
                for k in range(1,13):
                    u=k/12
                    # Hair exits toward camera first, curling away from the aperture.
                    forward=(.92*u-.31*u*u) if dense and s>0 else (.63*u-.25*u*u)
                    rise=(.29*u+.68*u*u) if dense and s>0 else (.40*u+.52*u*u)
                    q=base+Vector((float(fan*(.25*u+.75*u*u)),-float(length*forward),float(s*length*rise)))
                    if k<=2:q+=no*.00024*unit
                    # The outer lash may approach a curved lid: ensure physical outward clearance,
                    # not an intersecting rigid chord through skin or corneal tissue.
                    skin_hit=ray(q.x,q.z,skin);eye_hit=ray(q.x,q.z,oc)
                    foremost=[h[0].y for h in (skin_hit,eye_hit) if h is not None]
                    if foremost:q.y=min(q.y,min(foremost)-unit*(.00012+.00018*math.sin(math.pi*u)))
                    arc.append(q)
                if any(oc.collision(a,b) is not None for a,b in zip(arc,arc[1:])):reject[side+'_'+band+'_eye_axis']+=1;continue
                contacts=picks(skin,arc,0)
                if not contacts or contacts[0]>1 or any(k>1 for k in contacts):reject[side+'_'+band+'_skin_reentry']+=1;continue
                dmin=min(oc.nearest(a)[3]for a in arc)
                rad=unit*(rng.uniform(.000045,.000070) if dense and s>0 else rng.uniform(.000035,.000057))*(1.0 if s>0 else .72)
                if dmin<rad*1.3:reject[side+'_'+band+'_thickness_clearance']+=1;continue
                rr=[rad*(1-.88*(k/12)**1.7)for k in range(13)]
                root_depth.append((base-p).dot(no));clearance.append(dmin);lvals.append(sum((b-a).length for a,b in zip(arc,arc[1:])))
                paths.append(arc);radii.append(rr);kept+=1
            meta[side+'_'+band]={'requested':N,'accepted':kept,'roots_unavailable':roots_rejected,
                  'root_inset_world':statistics(root_depth),'minimum_optic_clearance_world':statistics(clearance),'arc_length_world':statistics(lvals)}
    return paths,radii,{'by_eyelid':meta,'rejected':dict(reject),'optic_axis_collisions':0,'skin_reentry_after_root':0}

def brow_paths(face, optics, rng, width, count=250):
    paths=[];radii=[];stats={}
    unit=width/.155
    for side,(sphere,eye) in optics.items():
        lo,hi=sphere.bounds();sgn=1 if side=='L' else -1
        inner=min(abs(lo[0]),abs(hi[0]))-.001*unit;outer=max(abs(lo[0]),abs(hi[0]))+.008*unit
        ztop=hi[2];kept=0;rejected=0
        for j in range(count):
            t=(j+rng.random())/count
            envelope=.0016*unit*(.45+.55*math.sin(math.pi*t)**.55)
            x=sgn*(inner+(outer-inner)*t)
            z=ztop+unit*(.0073+.0048*math.sin(math.pi*(t*.94))-.0033*t)+rng.uniform(-envelope,envelope)
            st=face.ray(Vector((x,-.55,z)),Vector((0,1,0)),1.)
            if st is None:rejected+=1;continue
            q,n,_,_,_=st
            if n.y>0:n=-n
            base=q-n*.00011*unit;arc=[base];length=unit*rng.uniform(.0017,.0043)
            tilt=(1-smooth(t))*1.05-.10;failed=False
            for i in range(1,8):
                u=i/7;xx=x+sgn*length*(.40+.50*t)*u;zz=z+length*(tilt*u-.18*u*u)
                h=face.ray(Vector((xx,-.55,zz)),Vector((0,1,0)),1.)
                if h is None:failed=True;break
                p,n0,_,_,_=h
                if n0.y>0:n0=-n0
                arc.append(p+n0*unit*(.00024+.00013*math.sin(math.pi*u)))
            if failed or any(eye.collision(a,b) is not None for a,b in zip(arc,arc[1:])) or any(k>0 for k in picks(face,arc,0)):
                rejected+=1;continue
            radius=unit*rng.uniform(.000028,.000047)
            paths.append(arc);radii.append([radius*(1-.90*(i/7)**1.4)for i in range(8)]);kept+=1
        stats[side]={'requested':count,'accepted':kept,'rejected':rejected}
    return paths,radii,stats

def hair_material(name,kind,detail=False):
    m=bpy.data.materials.new(name);m.diffuse_color=(.24,.17,.112,1) if kind=='scalp' else (.06,.04,.031,1);m.use_nodes=True
    nt=m.node_tree;nt.nodes.clear()
    out=nt.nodes.new('ShaderNodeOutputMaterial')
    hair=nt.nodes.new('ShaderNodeBsdfHairPrincipled')
    try:hair.parametrization='DIRECT'
    except TypeError:pass
    info=nt.nodes.new('ShaderNodeHairInfo')
    ramp=nt.nodes.new('ShaderNodeValToRGB')
    if kind=='scalp':
        # Generic ash/warm-brown family; exact hair tint is unverified.
        ramp.color_ramp.elements[0].color=(.072,.051,.037,1)
        ramp.color_ramp.elements[1].color=(.235,.172,.113,1)
        mix=nt.nodes.new('ShaderNodeMixRGB');mix.blend_type='MULTIPLY'
        mix.inputs[2].default_value=(.58,.60,.63,1)
        mul=nt.nodes.new('ShaderNodeMath');mul.operation='SUBTRACT';mul.inputs[0].default_value=1
        nt.links.new(info.outputs['Intercept'],mul.inputs[1]);nt.links.new(mul.outputs[0],mix.inputs[0])
        nt.links.new(ramp.outputs['Color'],mix.inputs[1]);nt.links.new(mix.outputs[0],hair.inputs['Color'])
    else:
        ramp.color_ramp.elements[0].color=(.018,.012,.009,1) if detail and kind=='lash' else (.036,.024,.019,1)
        ramp.color_ramp.elements[1].color=(.044,.031,.023,1) if detail and kind=='lash' else (.078,.053,.039,1)
        nt.links.new(ramp.outputs['Color'],hair.inputs['Color'])
    nt.links.new(info.outputs['Random'],ramp.inputs[0]);nt.links.new(hair.outputs[0],out.inputs['Surface'])
    for nam,value in [('Roughness',.36 if kind=='scalp' else .48 if detail and kind=='lash' else .42),('Radial Roughness',.44),('Coat',.15)]:
        if nam in hair.inputs:hair.inputs[nam].default_value=value
    return m
def make_curves(scene,name,colname,paths,radii,material):
    if colname in bpy.data.collections:raise ValueError('Groom collection exists; never overwrite: '+colname)
    c=bpy.data.collections.new(colname);scene.collection.children.link(c)
    d=bpy.data.hair_curves.new(name);d.add_curves([len(p)for p in paths])
    V=np.asarray([tuple(q)for p in paths for q in p],dtype=np.float32)
    R=np.asarray([r for rr in radii for r in rr],dtype=np.float32)
    d.attributes['position'].data.foreach_set('vector',V.reshape(-1))
    att=d.attributes.get('radius') or d.attributes.new('radius','FLOAT','POINT');att.data.foreach_set('value',R)
    d.materials.append(material)
    ob=bpy.data.objects.new(name,d);c.objects.link(ob)
    ob['intent']='Static native fibers on the frozen evaluated carrier; no dynamic bind or photo extraction; optional layer'
    return c,ob,{'curves':len(paths),'points':len(V),'radius_world':statistics(R),'bounds_world':[V.min(axis=0).astype(float).tolist(),V.max(axis=0).astype(float).tolist()],
        'position_sha256':hashlib.sha256(V.tobytes()).hexdigest(),'radius_sha256':hashlib.sha256(R.tobytes()).hexdigest()}

def default_optical_names(prefix):
    return {side:{k:prefix+' | '+name+' '+side for k,name in
            {'sclera':'Scleral volume','cornea':'Corneal shell','iris':'Iris diaphragm','pupil':'Pupil baffle'}.items()}for side in 'LR'}

def build_facial_groom(scene,face_name,optical_names=None,seed=2901,prefix='D29',dense=False):
    """Freeze only the thin independently editable lashes/brows. No scalp guide or liner."""
    if bpy.context.window.scene!=scene:bpy.context.window.scene=scene
    bpy.context.view_layer.update()
    face=scene.objects[face_name];face_surface=Surface([face]);width=float(face_surface.bounds()[1][0]-face_surface.bounds()[0][0])
    optical_names=optical_names or default_optical_names(prefix)
    optics={side:(Surface([scene.objects[n['sclera']]]),Surface([scene.objects[v]for v in n.values()])) for side,n in optical_names.items()}
    lpaths,lradii,lqa=lash_paths(face_surface,optics,face_surface,random.Random(seed+11),width,dense=dense)
    if not lpaths:raise RuntimeError('No eyelid roots satisfy the contact gate')
    L,ob,lstat=make_curves(scene,prefix+' | Lashes • strand groom',prefix+' | Lashes • native groom',lpaths,lradii,hair_material(prefix+' | Neutral lash fibers','lash',detail=dense))
    print('LASH_READY',json.dumps(lstat|lqa),flush=True)
    brows=None;bstats={}
    bpaths,bradii,bqa=brow_paths(face_surface,optics,random.Random(seed+23),width)
    if bpaths:
        brows,_,bstats=make_curves(scene,prefix+' | Brows • strand groom',prefix+' | Brows • native groom',bpaths,bradii,hair_material(prefix+' | Neutral brow fibers','brow'))
        bstats['by_side']=bqa
        print('BROW_READY',json.dumps(bstats),flush=True)
    return {'collections':[L.name]+([brows.name] if brows else []),'lashes':lstat|lqa,'brows':bstats,'carrier':face.name,'dense_lashes':bool(dense)}

def build_scalp_groom(scene,face_name,support_name,ear_names=(),seed=2901,hair_count=20000,prefix='D29'):
    """Build and check a new scalp-only optional layer, independently of facial hairs."""
    if bpy.context.window.scene!=scene:bpy.context.window.scene=scene
    bpy.context.view_layer.update()
    face=scene.objects[face_name];support=scene.objects[support_name]
    face_surface=Surface([face]);skin=Surface([face,support]);ears=[scene.objects[n]for n in ear_names]
    obstacles=Surface([face,support]+ears)
    width=float(face_surface.bounds()[1][0]-face_surface.bounds()[0][0])
    hpaths,hradii,hqa=scalp_paths(skin,obstacles,face_surface,random.Random(seed),hair_count,width)
    if not hpaths:raise RuntimeError('No scalp roots pass the contact gate')
    H,ob,hstat=make_curves(scene,prefix+' | Scalp • strand groom',prefix+' | Scalp • native groom',hpaths,hradii,hair_material(prefix+' | Neutral dimensional strands','scalp'))
    return {'collections':[H.name],'scalp':hstat|hqa,'carrier':face.name,'support':support.name,'ears':[o.name for o in ears]}

def build_groom(scene,face_name,support_name,optical_names=None,ear_names=(),seed=2901,hair_count=20000,prefix='D29',dense_lashes=False):
    """Build three independent native static layers, after carrier & optics have been frozen."""
    result=build_facial_groom(scene,face_name,optical_names,seed=seed,prefix=prefix,dense=dense_lashes)
    hh=build_scalp_groom(scene,face_name,support_name,ear_names=ear_names,seed=seed,hair_count=hair_count,prefix=prefix)
    cols=result['collections']+hh['collections'];result.update(hh);result['collections']=cols
    result['scope']='Native static strand centerlines, sampled root contact, piecewise segment collision. No animation, exact color or personal strand order.'
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scene',required=True)
    parser.add_argument('--face',required=True);parser.add_argument('--support',required=True)
    parser.add_argument('--optical-prefix',required=True);parser.add_argument('--ear',action='append',default=[])
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--hair-count',type=int,default=20000);parser.add_argument('--facial-only',action='store_true');parser.add_argument('--scalp-only',action='store_true');parser.add_argument('--dense-lashes',action='store_true');a=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    out=a.out.resolve();report=a.report.resolve();here=Path(__file__).resolve().parent
    if out.parent!=here or report.parent!=here:raise ValueError('QA output must be in agent directory')
    scene=bpy.data.scenes[a.scene]
    names={side:{k:a.optical_prefix+' | '+name+' '+side for k,name in {'sclera':'Scleral volume','cornea':'Corneal shell','iris':'Iris diaphragm','pupil':'Pupil baffle'}.items()}for side in 'LR'}
    result=build_facial_groom(scene,a.face,names,dense=a.dense_lashes) if a.facial_only else build_scalp_groom(scene,a.face,a.support,ear_names=a.ear,hair_count=a.hair_count) if a.scalp_only else build_groom(scene,a.face,a.support,names,ear_names=a.ear,hair_count=a.hair_count,dense_lashes=a.dense_lashes)
    result['input_sha256']=hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest()
    report.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True)
    print('NATIVE_COMPLETE',out)
if __name__=='__main__':main()
