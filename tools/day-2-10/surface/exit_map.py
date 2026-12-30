"""Native pupil/iris/cornea/sclera attribution. Bare anatomical scope, explicit ray variants.
One deterministic, unpolarized specular refraction path (no microfacet scattering,
reflection walk or brightness prediction). Source geometry is read-only.
"""
from pathlib import Path
import argparse,math,json,hashlib,sys
from collections import Counter,defaultdict
import bpy,numpy as np
from mathutils import Vector
sys.dont_write_bytecode=True;sys.path.insert(0,str(Path(__file__).parent))
from ray_common import Mesh,nearest,transmit,hit_class,camera,shadow,light_samples,stats,EPS,N_CORNEA,N_CHAMBER
NAMES=['unsampled','none','skin','sclera','iris','pupil','iris_root','outer_cornea','before_back_skin','before_back_sclera','before_back_iris','before_back_pupil','before_back_iris_root','after_back_skin','after_back_sclera','after_back_iris','after_back_pupil','after_back_iris_root','after_back_none','TIR_back','no_back','nonfront','TIR_front']
MODES=['eye_pos72','eye_neg63','eyes_front','eyes_neg35','eyes_pos35','eye_pos67','eye_pos77','eye_neg58','eye_neg68']
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def path(first,d,opaque,refract=True):
    if first is None or first[1].role!='cornea':return hit_class(first),first,None,None,None
    _,shell,p,n,label=first
    if label!=0:return 'nonfront',None,None,None,None
    travel=transmit(d,n,1,N_CORNEA) if refract else d
    if travel is None:return 'TIR_front',None,None,None,None
    q=p+travel*EPS
    back=shell.hit(q,travel,True);inner=nearest(opaque,q,travel,True)
    if inner is not None and (back is None or inner[0]+EPS<back[0]):
        return 'before_back_'+hit_class(inner),inner,back,None,None if back is None else (back[0]-inner[0])*1000
    if back is None or back[4]!=1:return 'no_back',None,back,None,None
    _,_,p,n,_=back
    out=transmit(travel,n,N_CORNEA,N_CHAMBER) if refract else travel
    if out is None:return 'TIR_back',None,back,None,None
    h=nearest(opaque,p+out*EPS,out,True)
    return 'after_back_'+hit_class(h),h,back,out,None

class Frame:
    def __init__(self,iris):
        # Exact inherited native iris mesh; two 16×128 annular rings. Derive axis
        # from the actual anterior and posterior bore centroids; no Empty marker
        # dependency, no calibration to a reference. Forward vector points anterior.
        assert len(iris.verts)==4096
        self.o=sum(iris.verts[:128],Vector((0,0,0)))/128
        rear=sum(iris.verts[-128:],Vector((0,0,0)))/128
        self.a=(self.o-rear).normalized()
        assert self.a.length>.999 and self.a.y<-.85
        self.u=Vector((0,0,1)).cross(self.a).normalized();self.v=self.a.cross(self.u).normalized()
        pts=iris.verts[1920:2048]; xz=np.array([(float((p-self.o).dot(self.u)),float((p-self.o).dot(self.v))) for p in pts])
        ang=np.arctan2(xz[:,1],xz[:,0]);rad=np.linalg.norm(xz,axis=1)
        table=np.linspace(-math.pi,math.pi,720,endpoint=False)
        self.radial=np.interp(table,ang,rad,period=2*math.pi)
        self.depth=np.array([-(p-self.o).dot(self.a)*1000 for p in pts])
    def datum(self,p):
        v=p-self.o; x,z=float(v.dot(self.u)),float(v.dot(self.v))
        theta=math.atan2(z,x);r=math.hypot(x,z)
        limb_index=int(round((theta+math.pi)/(2*math.pi)*720))%720
        return (r*1000,(r-self.radial[limb_index])*1000,-float(v.dot(self.a))*1000,math.degrees(theta))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sha256',required=True);p.add_argument('--scene-index',required=True,type=int);p.add_argument('--prefix',required=True)
    p.add_argument('--preset',type=Path,required=True);p.add_argument('--preset-sha',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--step',type=int,default=2);p.add_argument('--domain-stats',action='store_true',help='include explicit scleral material labels');p.add_argument('--modes',nargs='+',default=MODES)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);assert digest(bpy.data.filepath)==a.sha256 and digest(a.preset)==a.preset_sha
    s=next(s for s in bpy.data.scenes if s.name.startswith(f'{a.scene_index:02d} |'));bpy.context.window.scene=s;bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
    preset=json.loads(a.preset.read_text())
    opaque=[];shells=[];frames={}
    for side in ('R','L'):
        for role,name in [('cornea','Corneal shell'),('sclera','Scleral volume'),('iris','Iris diaphragm'),('pupil','Pupil baffle')]:
            mesh=Mesh(s.objects[f'{a.prefix} | {name} {side}'],role,side,dg)
            if role=='cornea':shells.append(mesh)
            else:opaque.append(mesh)
            if role=='iris':frames[side]=Frame(mesh)
    for name in ('FaceFit and folded lid margins','Cranial vault and cervical support'):
        opaque.append(Mesh(s.objects[f'{a.prefix} | {name}'],'skin','-',dg))
    all_=opaque+shells
    lights={k:light_samples(preset,k) for k in ('window_left','window_right')}
    a.out.mkdir(parents=True,exist_ok=True)
    report={'source_sha':a.sha256,'scene':s.name,'preset_sha':a.preset_sha,'step':a.step,'mode_names':a.modes,
     'scope':'Bare optics only, same frozen ortho raster & pixel centres. No cornea=bypass first opaque; straight through glass=n=1 geometric interfaces retained; A true directed Snell with relative BACK 1.376/1.336. Mapping single direct transmission, not a render or complete light transport. Illumination blocker: native shadow-pass approximation, 5 deterministic area samples. Iris radial perimeter is measured from actual inherited outer anterior ring around the axis from the native anterior/posterior bore centroids; azimuth uses model axes, numbers are model-only.',
     'class_names':NAMES,'rows':{}}
    for mode in a.modes:
        m=preset['modes'][mode];w,h=m['size'];cam,right,up,d=camera(preset,m);step=m['span']/w
        bounds=(round(w*.12),round(h*.27),round(w*.88),round(h*.70))
        maps=np.zeros((4,h,w),dtype=np.uint8)
        sides=np.zeros((h,w),dtype=np.uint8)
        ncounts=[Counter() for i in range(4)]
        transitions=defaultdict(Counter);per={}
        geom=defaultdict(lambda:defaultdict(list));domains=defaultdict(Counter)
        points=[];shadow_counters=defaultdict(Counter)
        for y in range(bounds[1],bounds[3],a.step):
            for x in range(bounds[0],bounds[2],a.step):
                o=cam+(x+.5-w/2)*step*right+(h/2-y-.5)*step*up
                f=nearest(all_,o,d,True)
                if not f or f[1].role!='cornea':
                    role=hit_class(f);codes=(role,role,role,role)
                    if f and f[1].role!='skin':sides[y,x]=1 if f[1].side=='R' else 2
                    if f and f[1].role=='sclera':domains['direct_sclera'][str(f[4])]+=1
                else:
                    role='outer_cornea';side=f[1].side;sides[y,x]=1 if side=='R' else 2
                    bypass=hit_class(nearest(opaque,o,d,True))
                    straight,_,_,_,_=path(f,d,opaque,False)
                    actual,term,rear,finaldir,earlygap=path(f,d,opaque,True)
                    codes=(role,bypass,straight,actual)
                    transitions[actual][bypass]+=1
                    transitions['straight:'+straight][bypass]+=1
                    per.setdefault(side,Counter())[actual]+=1
                    frame=frames[side]
                    if actual in ('before_back_sclera','after_back_sclera'):
                        domains[actual][str(term[4])]+=1
                        g=geom[actual];fr=frame.datum(f[2]);g['FRONT_r_minus_iris_perimeter_mm'].append(fr[1]);g['FRONT_r_mm'].append(fr[0])
                        e=frame.datum(rear[2]) if rear is not None else None
                        t=frame.datum(term[2])
                        if e:
                            g['BACK_r_mm'].append(e[0]);g['BACK_r_minus_iris_perimeter_mm'].append(e[1]);g['BACK_axis_depth_mm'].append(e[2])
                        if earlygap is not None:g['before_BACK_gap_mm'].append(earlygap)
                        if actual.startswith('after_back'):
                            g['BACK_to_opaque_mm'].append(term[0]*1000)
                            g['angular_bend_deg'].append(math.degrees(finaldir.angle(d)))
                        g['opaque_r_minus_iris_perimeter_mm'].append(t[1]);g['opaque_axis_depth_mm'].append(t[2])
                        if e:
                            points.append((x,y,side,actual,bypass,*fr,*e,*t,term[0]*1000,earlygap if earlygap is not None else -1.))
                        for key,targets in lights.items():
                            counter=shadow_counters[actual+' / '+key]
                            E=[shadow(term,k,opaque)[0] for k in targets]
                            counter['centre_'+E[0]]+=1;counter['all_five_not_clear']+=int('clear' not in E);counter['sites']+=1
                for i,role in enumerate(codes):
                    maps[i,y,x]=NAMES.index(role);ncounts[i][role]+=1
        # Stable per-view incremental output.
        j={'bounds':[w,h,*bounds],'pose':{'az':m['az'],'el':m['el']},'first':dict(ncounts[0]),
           'without_cornea':dict(ncounts[1]),'straight_interfaces':dict(ncounts[2]),'native_A':dict(ncounts[3]),
           'cornea_first_actual_vs_bypass':{k:dict(v) for k,v in transitions.items()},'cornea_first_per_side':per,
           'limb_relative_mm':{kind:{k:stats(v) for k,v in data.items()} for kind,data in geom.items()},'shadow':shadow_counters}
        if a.domain_stats:j['terminal_sclera_tissue_domains']=domains
        report['rows'][mode]=j
        np.savez_compressed(a.out/(mode+'.npz'),class_maps=maps,eye_side=sides)
        np.save(a.out/(mode+'-scleral-sites.npy'),np.array(points,dtype='U35'))
        (a.out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
        print(mode,{k:ncounts[3][k] for k in ('sclera','before_back_sclera','after_back_sclera','after_back_iris','after_back_pupil')},flush=True)
    assert digest(bpy.data.filepath)==a.sha256
if __name__=='__main__':main()
