"""Project exact opaque-first sclera samples back onto original native scleral mesh.
Analysis only, no render and no geometry/material modification. Ring interpolation uses
explicit inherited 70x128 native annulus; fails if the source topology is different.
"""
import argparse,hashlib,json,sys,math
from collections import Counter
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector
sys.dont_write_bytecode=True
p=argparse.ArgumentParser()
p.add_argument('--tools',type=Path,required=True);p.add_argument('--map',type=Path,required=True)
p.add_argument('--preset',type=Path,required=True);p.add_argument('--input-sha',required=True);p.add_argument('--out',type=Path,required=True)
p.add_argument('--scene-index',type=int,required=True);p.add_argument('--prefix',required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);sys.path.insert(0,str(a.tools))
from ray_common import camera,Mesh,digest
from exit_map import Frame
assert digest(bpy.data.filepath)==a.input_sha
summary=json.loads((a.map/'summary.json').read_text())
assert digest(a.preset)==summary['preset_sha'] and summary['source_sha']==a.input_sha
s=next(s for s in bpy.data.scenes if s.name.startswith(f'{a.scene_index:02} |'));bpy.context.window.scene=s;bpy.context.view_layer.update()
dg=bpy.context.evaluated_depsgraph_get()
preset=json.loads(a.preset.read_text())
sclera={sid:Mesh(s.objects[f'{a.prefix} | Scleral volume {sid}'],'sclera',sid,dg) for sid in ('R','L')}
frames={sid:Frame(Mesh(s.objects[f'{a.prefix} | Iris diaphragm {sid}'],'iris',sid,dg)) for sid in ('R','L')}
for m in sclera.values():assert len(m.verts)==8962
tables={}
def ring_theta(v):
    if v in (0,8961):return (-1 if v==0 else 70,None)
    i=v-1;return i//128,(i%128)*360/128
def interpolate_ring(ids,weights):
    r=np.array([ring_theta(i)[0] for i in ids],float)
    k=np.array([ring_theta(i)[1] if ring_theta(i)[1] is not None else np.nan for i in ids],float)
    vec=np.sum(np.exp(1j*np.radians(k[~np.isnan(k)]))*weights[~np.isnan(k)])
    ang=float(np.degrees(np.angle(vec))%360) if np.abs(vec)>1e-6 else None
    return float(r.dot(weights)),ang
def barycentric(p,a,b,c):
    ab,ac,aq=b-a,c-a,p-a
    x,y,z=ab.dot(ab),ab.dot(ac),ac.dot(ac);det=x*z-y*y
    assert abs(det)>1e-26
    m,k=aq.dot(ab),aq.dot(ac);u,v=(z*m-y*k)/det,(x*k-y*m)/det
    return np.array([1-u-v,u,v])
def sector(ang):return int(math.floor((ang+22.5)%360/45))*45
def summarize(data):
    r=np.array([p[2] for p in data])
    angle=np.array([p[3] for p in data])
    delta=np.minimum(np.abs((angle+180)%360-180),np.abs(angle-180))
    near=lambda ring,da: int(((r>=29.99)&(r<=ring+1e-5)&(delta<=da)).sum())
    h=Counter((math.floor(t+1e-6),sector(az)) for t,az in zip(r,angle))
    return {'count':len(r),'ring_min_p10_p50_p90_max':np.percentile(r,[0,10,50,90,100]).round(4).tolist(),
    'sector_counts':dict(Counter(sector(x) for x in angle)),
    'ring30to32_within22.5deg_of_k0_or64':near(32,22.5),'ring30to34_within22.5deg_of_k0_or64':near(34,22.5),
    'ring30to32_within45deg_of_k0_or64':near(32,45),'ring30to34_within45deg_of_k0_or64':near(34,45),
    'ring_sector_counts':{f'{r}/{s}':n for (r,s),n in sorted(h.items())}}
for name in summary['mode_names']:
    n=np.load(a.map/f'{name}.npz');maps=n['class_maps'];side=n['eye_side']
    m=preset['modes'][name];w,h=m['size'];cam,right,up,d=camera(preset,m);step=m['span']/w
    scl=summary['class_names'].index('sclera')
    values={}
    for sid,code in (('R',1),('L',2)):
        pts=[]
        for y,x in np.argwhere((maps[0]==scl)&(side==code)):
            o=cam+float((x+.5-w/2)*step)*right+float((h/2-y-.5)*step)*up
            mesh=sclera[sid]
            q,N,i,t=mesh.tree.ray_cast(o,d,.9)
            assert q is not None
            ids=mesh.tri[i];weights=barycentric(q,*[mesh.verts[j] for j in ids]);r,ang=interpolate_ring(ids,weights)
            if ang is None:continue
            v=frames[sid].datum(q);pts.append([int(x),int(y),r,ang,*v])
        if pts:values[sid]=summarize(pts);np.save(a.out.parent/f'{name}-{sid}-direct-sclera.npy',np.array(pts))
    tables[name]=values
a.out.write_text(json.dumps({'input_sha':a.input_sha,'source_map':summary['source_sha'],'scope':'Sampled direct first sclera only, native ring k with interpolated triangle coordinates; no inferred reference metrics and no predicted improvement. Analytical candidates only in same rings if local skin-contact locks allow. k0/64 directions are native topology, not image-side labels.','rows':tables},indent=2)+'\n')
assert digest(bpy.data.filepath)==a.input_sha
