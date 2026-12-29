"""Read-only, per-index B vs explicit candidate eyelash/liner/brow diagnostic."""
import argparse, csv, hashlib, json, math, sys
from pathlib import Path
from collections import defaultdict, Counter
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
p=argparse.ArgumentParser()
p.add_argument('--out',required=True,type=Path)
p.add_argument('--candidate-file',type=Path)
p.add_argument('--face',default='ChippaFaceFit')
p.add_argument('--eye-L',default='Eye aperture and iris • approximate L')
p.add_argument('--eye-R',default='Eye aperture and iris • approximate R')
p.add_argument('--render',action='store_true')
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]); out=a.out.resolve()
HERE=Path(__file__).resolve().parent
if out.parent!=HERE:raise ValueError('output must be an immediate child')
out.mkdir(exist_ok=True,mode=0o700)
nr=lambda v: None if v is None else float(v)
basepath=Path(bpy.data.filepath);scene=bpy.context.scene
face=bpy.data.objects['ChippaFaceFit'];eye={s:bpy.data.objects['Eye aperture and iris • approximate '+s] for s in 'LR'}
names={'Brows • broader freely editable fibers':(30,5,'brow'),'Upper lashes • optional lifted fibers':(40,5,'lash-optional')}
names.update({f'ChippaCosmetic_{band}_Lash_{s}':(60,6,'lash-D') for band in ('upper','lower') for s in 'LR'})
names.update({f'ChippaCosmetic_BrowDensity_{s}':(42,6,'brow-density') for s in 'LR'})
ribbons={name:kind for template,kind in [('ChippaCosmetic_RootLiner_{}','liner-D'),('ChippaCosmetic_BrowBody_{}','brow-ribbon'),('Optional soft upper liner {}','liner-optional')] for name in [template.format(z) for z in ('0','1') if 'Optional' in template]+[template.format(z) for z in 'LR' if 'Optional' not in template]}
objects={n:bpy.data.objects[n] for n in list(names)+list(ribbons)}
appearance=next((x for x in bpy.data.scenes if x.name.startswith('05')),None)
visible={n:[l.name for l in appearance.view_layers if n in l.objects] if appearance else [] for n in objects}
if a.candidate_file:
    request=[a.face,a.eye_L,a.eye_R]
    with bpy.data.libraries.load(str(a.candidate_file),link=False) as (src,dst):
        if a.face not in src.objects:raise KeyError(a.face)
        measure=tuple(n for n in request if n in src.objects)
        dst.objects=list(measure)
    loaded=dict(zip(measure,dst.objects))
    alt=loaded[a.face]; alt_eyes={s:loaded.get(n,eye[s]) for s,n in [('L',a.eye_L),('R',a.eye_R)]}
else:alt=None;alt_eyes=None
temp=bpy.data.collections.new('D24 audit temp');scene.collection.children.link(temp)
for o in set([face]+list(eye.values())+([] if not alt else [alt]+list(alt_eyes.values()))):temp.objects.link(o)
bpy.context.view_layer.update()
unit=1000*float(scene.unit_settings.scale_length)
def mesh(o):
    e=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=e.to_mesh()
    V=[e.matrix_world@v.co for v in m.vertices];F=[tuple(f.vertices) for f in m.polygons]
    e.to_mesh_clear()
    return V,F
def loops(verts,faces):
    edges=Counter()
    for f in faces:
        for i,j in zip(f,f[1:]+f[:1]):edges[tuple(sorted((i,j)))]+=1
    adj=defaultdict(set)
    for (i,j),n in edges.items():
        if n==1:adj[i].add(j);adj[j].add(i)
    out={}
    for s in 'LR':
        sign=1 if s=='L' else -1
        # Nominal sites verified for B. E may move edges slightly; select by extent, not vertex count.
        seeds=[i for i in adj if .014<sign*verts[i].x<.051 and .018<verts[i].z<.038 and len(adj[i])==2]
        if not seeds: continue
        fst=min(seeds);order=[fst];cur=min(adj[fst]);prev=fst
        while cur!=fst and cur not in order and len(adj[cur])==2:
            order.append(cur); nxt=next(iter(adj[cur]-{prev})); prev,cur=cur,nxt
        if cur==fst and len(order)>=8 and all(i in seeds for i in order):out[s]=order
    return out
def package(o,eyes):
    V,F=mesh(o);ivf={s:mesh(x) for s,x in eyes.items()}
    return dict(face=BVHTree.FromPolygons(V,F),eyes={s:BVHTree.FromPolygons(*vf) for s,vf in ivf.items()},verts=V,loop=loops(V,F),eye_bounds={s:np.array(vf[0]).min(axis=0).tolist()+np.array(vf[0]).max(axis=0).tolist() for s,vf in ivf.items()})
B=package(face,eye); A=package(alt,alt_eyes) if alt else None
def nearest(t,v):
    q,n,k,d=t.find_nearest(v)
    return d*unit,(v-q).dot(n)*unit,int(k),q
def seam(pack,v,s):
    if s not in pack['loop']:return None,None,None
    X=[pack['verts'][i] for i in pack['loop'][s]]
    min_d=1e8;case=None;inside=False
    for i,(l,r) in enumerate(zip(X,X[1:]+X[:1])):
        u=(r-l); f=min(1.,max(0.,(v-l).dot(u)/u.length_squared)) if u.length_squared>0 else 0
        q=l+f*u; di=(v-q).length
        if di<min_d:min_d=di;case=[pack['loop'][s][i],pack['loop'][s][(i+1)%len(X)]]
        if (l.z>v.z)!=(r.z>v.z) and v.x < (r.x-l.x)*(v.z-l.z)/(r.z-l.z)+l.x: inside=not inside
    return min_d*unit,inside,case
def front_visible(data,v,s):
    start=Vector((v.x,-.4,v.z)); direction=Vector((0,1,0))
    skin=data['face'].ray_cast(start,direction,.8)[0]
    eye=data['eyes'][s].ray_cast(start,direction,.8)[0]
    def y(q):return q.y if q is not None else float('inf')
    if skin is None and eye is None: return 'none',None
    first=min(y(skin),y(eye)); first_obj='skin' if y(skin)<=y(eye) else 'insert'
    return first_obj,(v.y-first)*unit
def side(where):
    return 'L' if where.x>=0 else 'R'
def probe(point,data,s):
    sf,sg,sp,hit=nearest(data['face'],point)
    ef,eg,ep,_=nearest(data['eyes'][s],point)
    sd,inside,edge=seam(data,point,s)
    first,behind=front_visible(data,point,s)
    return {'skin_d':sf,'skin_sign':sg,'skin_face':sp,'eye_d':ef,'eye_sign':eg,'eye_face':ep,'seam_d':sd,'seam_edge':edge,'seam_inside_XZ':inside,'front_first':first,'behind_front_mm':behind}
def samples(o):
    V=[o.matrix_world@v.co for v in o.data.vertices]
    if o.name not in names:
        for i,v in enumerate(V):yield 'ribbon_vertex',str(i),v
        return
    stride,ring,_=names[o.name]
    g=defaultdict(set)
    for e in o.data.edges:
        i,j=e.vertices;g[i].add(j);g[j].add(i)
    assert len(V)%stride==0
    for i in range(0,len(V),stride):
        block=set(range(i,i+stride)); assert all(g[j]<=block for j in block); seen={i}; todo=[i]
        while todo:
            j=todo.pop();ends=g[j]-seen;seen|=ends;todo.extend(ends)
        assert seen==block
        origin=sum(V[i:i+ring],Vector((0,0,0)))/ring
        yield 'root_center',f'{i}-{i+ring-1}',origin
        for j in range(i,i+ring):yield 'root_ring',str(j),V[j]
        if names[o.name][2].startswith('lash'):
            for j in range(i+ring,i+stride,ring):
                yield 'shaft_center',f'{j}-{j+ring-1}',sum(V[j:j+ring],Vector((0,0,0)))/ring
hashof=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
report={'native_base_sha':hashof(basepath),'candidate_sha':hashof(a.candidate_file) if alt else None,'candidate_face':alt.name if alt else None,'candidate_eyes':{s:o.name for s,o in alt_eyes.items()} if alt else {},'bpy':bpy.app.version_string,'unit_mm_per_unit':unit,'assumed_seam_face_loop':B['loop'],'candidate_seam_face_loop':A['loop'] if A else {},'groups':{},'method':'Unsigned closest distances; corresponding signed local triangle-normal component is not a robust inside test for an open mesh. Projected aperture (XZ), front depth ray (-Y), and 3D seam distance are separate diagnostics.'}
rows=[]
from statistics import median
for name,o in objects.items():
    gg=defaultdict(list)
    for typ,idx,v in samples(o):
        s=side(v)
        rec={'object':name,'layer':names[name][2] if name in names else ribbons[name],'sample':typ,'indices':idx,'side':s,'x_mm':float(v.x*unit),'y_mm':float(v.y*unit),'z_mm':float(v.z*unit)}
        z=probe(v,B,s);rec.update({'B_'+k:w for k,w in z.items()})
        if A:
            q=probe(v,A,s);rec.update({'E_'+k:w for k,w in q.items()})
            rec.update(delta_skin_d=q['skin_d']-z['skin_d'],delta_eye_d=q['eye_d']-z['eye_d'],
                       switches_aperture=z['seam_inside_XZ']!=q['seam_inside_XZ'] if None not in [z['seam_inside_XZ'],q['seam_inside_XZ']] else None,
                       skin_local_cross=(z['skin_sign']<-.02 and q['skin_sign']>.02) or (q['skin_sign']<-.02 and z['skin_sign']>.02),
                       eye_local_cross=(z['eye_sign']<-.02 and q['eye_sign']>.02) or (q['eye_sign']<-.02 and z['eye_sign']>.02),
                       front_owner_switch=q['front_first']!=z['front_first'])
            rec['front_visibility_switch']=None if z['behind_front_mm'] is None or q['behind_front_mm'] is None else ((z['behind_front_mm']<-.02 and q['behind_front_mm']>.02) or (z['behind_front_mm']>.02 and q['behind_front_mm']<-.02))
        rows.append(rec);gg[typ].append(rec)
    obj={'collections':[c.name for c in o.users_collection],'active_appearance_view_layers':visible[name],'parent':getattr(o.parent,'name',None),'mods':[m.name for m in o.modifiers],'constraints':[c.name for c in o.constraints],'tags':{k:str(o[k]) for k in o.keys()},'sets':{}}
    def quant(rs,k):
        vv=[r[k] for r in rs if r.get(k) is not None]
        return dict(zip(('min','p50','p95','max'),map(float,np.quantile(vv,(0,.5,.95,1))))) if vv else {}
    for typ,rs in gg.items():
        qs={k:quant(rs,k) for k in ('B_skin_d','B_skin_sign','B_eye_d','B_seam_d','B_behind_front_mm')}
        qs.update(samples=len(rs),in_XZ_aperture=sum(r['B_seam_inside_XZ'] is True for r in rs),front_first=dict(Counter(r['B_front_first'] for r in rs)))
        if A:
            qs.update({k:quant(rs,k) for k in ('E_skin_d','E_skin_sign','E_eye_d','E_seam_d','E_behind_front_mm','delta_skin_d','delta_eye_d')})
            qs.update({k:[r['indices'] for r in rs if r.get(k)] for k in ('switches_aperture','skin_local_cross','eye_local_cross','front_owner_switch','front_visibility_switch')})
        obj['sets'][typ]=qs
    report['groups'][name]=obj
with (out/'samples.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
print('COMPLETE_SAMPLES',len(rows))
if not a.render:sys.exit(0)
s=bpy.data.scenes.new('D24_lid_readonly')
s.render.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=24;s.cycles.seed=11;s.cycles.max_bounces=2;s.cycles.use_denoising=False
s.render.threads_mode='FIXED';s.render.threads=2
s.render.resolution_x=540;s.render.resolution_y=236;s.render.resolution_percentage=100
s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB'
s.render.use_compositing=False;s.view_settings.view_transform='AgX'
world=bpy.data.worlds.new('D24 neutral');world.use_nodes=True;world.node_tree.nodes.get('Background').inputs[0].default_value=(.24,.24,.24,1);world.node_tree.nodes.get('Background').inputs[1].default_value=.5;s.world=world
def diffuse(name,rgb):
    m=bpy.data.materials.new(name);m.use_nodes=True
    nd=m.node_tree.nodes.get('Principled BSDF');nd.inputs['Base Color'].default_value=rgb+(1,);nd.inputs['Roughness'].default_value=.7
    return m
clay=diffuse('Diagnostic gray',(.43,.43,.43)); lash=diffuse('Diagnostic root fibers',(.055,.041,.039))
def add(o,material=None):
    cp=o.copy();cp.data=o.data.copy();cp.hide_render=False;s.collection.objects.link(cp)
    if material:
        cp.data.materials.clear();cp.data.materials.append(material)
        if cp.type=='MESH':
            for poly in cp.data.polygons:poly.material_index=0
    return cp
for n in ('Neutral Key','Neutral Fill','Neutral Rim'):add(bpy.data.objects[n])
add(face,clay)
for eye_o in eye.values():add(eye_o)
camera=bpy.data.objects.new('D24 frontal macro',bpy.data.cameras.new('D24 frontal macro'));s.collection.objects.link(camera)
camera.location=(0,-.4,.039);camera.rotation_euler=(math.pi/2,0,0);camera.data.type='ORTHO';camera.data.ortho_scale=.103;s.camera=camera
lashes=[add(o,lash) for n,o in objects.items() if n in names and names[n][2]=='lash-D']
lin=[add(o) for n,o in objects.items() if n in ribbons and ribbons[n]=='liner-D']
for i,shown in enumerate(([],lashes,lin,lashes+lin)):
    for o in lashes+lin:o.hide_render=o not in shown
    s.render.filepath=str(out/(str(i)+'_native.png'));bpy.ops.render.render(scene=s.name,write_still=True)
print('COMPLETE_RENDER')
