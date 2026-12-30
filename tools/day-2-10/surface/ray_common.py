"""Direct eye and window paths on exact evaluated model. No SSS integration, no render.
At the actual first-hit scleral point visible to camera, test both key centres plus
four interior corners against the original opaque scene. Cornea's F2/A shadow-ray
Transparent approximation intentionally matches current native direct shadow.
"""
import argparse,hashlib,json,math,sys
from pathlib import Path
from collections import Counter
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
EPS=8e-7
N_CORNEA=1.376
N_CHAMBER=1.336
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class Mesh:
    __slots__=('name','role','side','tree','verts','tri','norms','ids')
    def __init__(self,obj,role,side,dg):
        o=obj.evaluated_get(dg);m=o.to_mesh();w=o.matrix_world;n=w.to_3x3().inverted_safe().transposed()
        self.name=obj.name;self.role=role;self.side=side
        try:
            self.verts=[w@v.co for v in m.vertices];m.calc_loop_triangles()
            self.tri=[tuple(t.vertices) for t in m.loop_triangles]
            self.norms=[tuple((n@m.corner_normals[i].vector).normalized() for i in t.loops) for t in m.loop_triangles]
            attr=m.attributes.get('D28_OpticalBoundary') if role=='cornea' else m.attributes.get('D29_IrisBoundary') if role=='iris' else m.attributes.get('D210_TissueInterface') if role=='sclera' else None
            self.ids=[attr.data[t.polygon_index].value for t in m.loop_triangles] if attr else None
            self.tree=BVHTree.FromPolygons(self.verts,self.tri,all_triangles=True)
        finally:o.to_mesh_clear()
    def hit(self,p,d,smooth=False):
        q,n,i,t=self.tree.ray_cast(p,d,.9)
        if q is None:return None
        if smooth:
            a,b,c=(self.verts[k] for k in self.tri[i]);ab,ac,aq=b-a,c-a,q-a
            x,y,z=ab.dot(ab),ab.dot(ac),ac.dot(ac);det=x*z-y*y
            if abs(det)>1e-26:
                m,k=aq.dot(ab),aq.dot(ac);u,v=(z*m-y*k)/det,(x*k-y*m)/det
                an,bn,cn=self.norms[i]
                test=(an*(1-u-v)+bn*u+cn*v).normalized()
                if test.dot(n)>.15:n=test
        return (t,self,q,n,self.ids[i] if self.ids is not None else None)
def nearest(meshes,p,d,smooth=False):
    return min((h for mesh in meshes if (h:=mesh.hit(p,d,smooth)) is not None),key=lambda h:h[0],default=None)
def transmit(d,n,n1,n2):
    n=n if n.dot(d)<=0 else -n
    c=-d.dot(n);eta=n1/n2;sin2=eta*eta*(1-c*c)
    if sin2>=1:return None
    return (eta*d+(eta*c-math.sqrt(max(0,1-sin2)))*n).normalized()
def hit_class(h):
    if not h:return 'none'
    return 'iris_root' if h[1].role=='iris' and h[4]==1 else h[1].role
def direct_camera(first,d,opaque):
    if not first:return 'none',None,None
    if first[1].role!='cornea':return hit_class(first),first,None
    _,shell,p,n,label=first
    if label!=0:return 'nonfront',None,None
    d=transmit(d,n,1,N_CORNEA)
    if d is None:return 'TIR_front',None,None
    p=p+d*EPS
    back=shell.hit(p,d,True);inner=nearest(opaque,p,d,True)
    if inner is not None and (back is None or inner[0]+EPS<back[0]):
        return 'before_back_'+hit_class(inner),inner,None
    if back is None or back[4]!=1:return 'no_back',None,None
    _,_,p,n,_=back;d=transmit(d,n,N_CORNEA,N_CHAMBER)
    if d is None:return 'TIR_back',None,None
    h=nearest(opaque,p+d*EPS,d,True)
    return 'after_back_'+hit_class(h),h,None
def camera(preset,m):
    az,el=map(math.radians,(m['az'],m['el']));offset=Vector((math.sin(az)*math.cos(el),-math.cos(az)*math.cos(el),math.sin(el)))
    target=Vector([m['x'],*m.get('target_yz',preset['focal_target_yz'])]);c=target+offset*m.get('distance',preset['camera']['distance'])
    M=(-offset).to_track_quat('-Z','Y').to_matrix()
    right,up,d=(Vector(M.col[0]),Vector(M.col[1]),-Vector(M.col[2]))
    return c,right,up,d
def light_samples(preset,name):
    _,pos,width,_,height=preset['lights'][name][0];c=Vector(pos)
    M=(Vector(preset['light_aim'])-c).to_track_quat('-Z','Y').to_matrix()
    return [c+x*width*M.col[0]+y*height*M.col[1] for x,y in ((0,0),(-.35,-.35),(-.35,.35),(.35,-.35),(.35,.35))]
def shadow(h,endpoint,opaque):
    _,mesh,p,n,_=h;d=endpoint-p;dist=d.length;d.normalize()
    b=nearest(opaque,p+d*EPS,d)
    facing=d.dot(n)
    if b is not None and b[0]<dist:
        typ='self' if b[1] is mesh else b[1].role
        return typ,facing,b[0]*1000
    return ('clear' if facing>0 else 'backfacing_clear'),facing,None
def stats(v):
    return [round(float(x),5) for x in np.percentile(v,[0,10,50,90,100])] if v else None
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--sha256',required=True);a.add_argument('--scene-index',type=int,required=True);a.add_argument('--prefix',required=True);a.add_argument('--preset',type=Path,required=True);a.add_argument('--preset-sha',required=True)
    a.add_argument('--output',type=Path,required=True);a.add_argument('--step',type=int,default=2);a.add_argument('--root-shadow',action='store_true',help='separate newly tagged iris root material-shadow audit only')
    x=a.parse_args(sys.argv[sys.argv.index('--')+1:]);assert digest(bpy.data.filepath)==x.sha256 and digest(x.preset)==x.preset_sha
    preset=json.loads(x.preset.read_text());s=next(s for s in bpy.data.scenes if s.name.startswith(f'{x.scene_index:02d} |'))
    bpy.context.window.scene=s;bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
    opaque=[];shells=[]
    for sid in ('R','L'):
        for r,name in [('cornea','Corneal shell'),('iris','Iris diaphragm'),('sclera','Scleral volume'),('pupil','Pupil baffle')]:
            item=Mesh(s.objects[f'{x.prefix} | {name} {sid}'],r,sid,dg)
            (shells if r=='cornea' else opaque).append(item)
    for name in ('FaceFit and folded lid margins','Cranial vault and cervical support'):
        opaque.append(Mesh(s.objects[f'{x.prefix} | {name}'],'skin','-',dg))
    all_=opaque+shells
    light_names=('window_left','window_right','rim_opposed')
    key_targets={name:light_samples(preset,name) for name in light_names}
    report={'source_sha':x.sha256,'preset_sha':x.preset_sha,'scene':s.name,'step_px':x.step,'root_shadow_only':x.root_shadow,'subsurface_scale_I_mm':.92,
     'scope':'One Snell path per native camera sample. Five deterministic samples per key. Opaque visibility as used by native A shadow-transparent shell. No luminosity prediction, microfacet or multibounce integration. Self distance = distance along test shadow segment to next same scleral face, not SSS mean free path.', 'rows':{}}
    for camera_name in ('eye_pos72','eye_neg63','eyes_front'):
        m=preset['modes'][camera_name];w,h=m['size'];c,right,up,d=camera(preset,m);step=m['span']/w
        bounds=(round(w*.12),round(h*.27),round(w*.88),round(h*.70))
        counts=Counter();site={};sclera_count=Counter()
        classes=np.full((h,w),0,dtype=np.uint8)
        for yy in range(bounds[1],bounds[3],x.step):
            for xx in range(bounds[0],bounds[2],x.step):
                p=c+(xx+.5-w/2)*step*right+(h/2-yy-.5)*step*up
                first=nearest(all_,p,d,True);type_,q,_=direct_camera(first,d,opaque)
                counts[type_]+=1
                if q is None:continue
                root=(q[1].role=='iris' and q[4]==1)
                if x.root_shadow and not root:continue
                if not x.root_shadow and q[1].role!='sclera':continue
                sclera_count[type_]+=1
                classes[yy,xx]=4 if root else 1 if type_=='sclera' else 2 if type_.startswith('after_back') else 3
                for lname,endpoints in key_targets.items():
                    v=site.setdefault((type_,lname),dict(counts=Counter(),centres=Counter(),all_blocked=0,samples=0,selfdist=[],front_self_distance=[],front_hits=0))
                    E=[shadow(q,target,opaque) for target in endpoints]
                    v['samples']+=1
                    v['centres'][E[0][0]]+=1
                    if not any(t[0]=='clear' for t in E):v['all_blocked']+=1
                    for typ,cosi,distance in E:
                        v['counts'][typ]+=1
                        if cosi>0:v['front_hits']+=1
                        if typ=='self':
                            v['selfdist'].append(distance)
                            if cosi>0:v['front_self_distance'].append(distance)
        rows={}
        for (type_,lname),v in site.items():
            rows.setdefault(type_,{})[lname]=dict(centre_blocker=v['centres'],all_5_not_clear=v['all_blocked'],sites=v['samples'],five_endpoint_blockers=v['counts'],front_facing_samples=v['front_hits'],
                self_segment_mm_min_p10_p50_p90_max=stats(v['selfdist']),front_facing_self_segment_mm_min_p10_p50_p90_max=stats(v['front_self_distance']))
        report['rows'][camera_name]={'sample_bounds':[w,h,*bounds],'first_opaque_class':counts,('root_visible_class' if x.root_shadow else 'sclera_visible_class'):sclera_count,'shadows':rows}
        np.savez_compressed(str(x.output.with_suffix(''))+'-'+camera_name+'.npz',sclera_classes=classes)
        print(camera_name,dict(counts),flush=True)
    x.output.write_text(json.dumps(report,indent=2)+'\n')
    assert digest(bpy.data.filepath)==x.sha256
if __name__=='__main__':main()
