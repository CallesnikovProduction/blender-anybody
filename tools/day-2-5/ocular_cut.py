"""Fixed cornea-inclusive model sections. Blender extracts world geometry; PNG is a plot, not a shaded render."""
import bpy,sys,json,argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,required=True);p.add_argument('--preset',type=Path,required=True);p.add_argument('--scene',required=True)
p.add_argument('--head',nargs='+',required=True)
p.add_argument('--eye',nargs='+',required=True)
p.add_argument('--cornea',nargs='*',default=[]);p.add_argument('--iris',nargs='*',default=[]);p.add_argument('--pupil',nargs='*',default=[])
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);a.out.mkdir(exist_ok=True,parents=True)
s=bpy.data.scenes[a.scene];bpy.context.window.scene=s;deps=bpy.context.evaluated_depsgraph_get()
cfg=json.loads(a.preset.read_text()); manifest={}
groups={'head':a.head,'eye':a.eye,'cornea':a.cornea,'iris':a.iris,'pupil':a.pupil};mesh={}
for role,objects in groups.items():
 for name in objects:
    o=s.objects[name].evaluated_get(deps)
    m=o.to_mesh()
    try:
        m.calc_loop_triangles()
        verts=np.array([list(o.matrix_world@v.co) for v in m.vertices])
        tris=verts[np.array([list(t.vertices) for t in m.loop_triangles])]
        mesh[name]=(role,tris)
    finally:o.to_mesh_clear()
def plane_trace(tris,axis,h):
    sides=tris[:,:,axis]-h; z=(sides.min(1)<=0)&(sides.max(1)>=0)
    S=[]
    for ti,d in zip(tris[z],sides[z]):
        points=[]
        for i,j in [(0,1),(1,2),(2,0)]:
            if abs(d[i])<1e-10:points.append(ti[i])
            if d[i]*d[j]<0:points.append(ti[i]+d[i]/(d[i]-d[j])*(ti[j]-ti[i]))
        pts=[]
        for point in points:
            if all(np.linalg.norm(point-q)>1e-10 for q in pts):pts.append(point)
        if len(pts)==2: S.append([pts[0].tolist(),pts[1].tolist()])
    return S
for q in cfg['sections']:
    k='XYZ'.index(q['axis']);h=q['value']
    manifest[q['id']]={**q,'objects':{name:{'role':role,'segments_xyz':plane_trace(tris,k,h)} for name,(role,tris) in mesh.items()}}
(a.out/'cuts.json').write_text(json.dumps({'scene':s.name,'section_contract':'absolute scene units; no measurements of person','sections':manifest},indent=2,ensure_ascii=False))
inks={'head':'#54413a','eye':'#258a75','cornea':'#c97649','iris':'#6653bd','pupil':'#20244b'}
fonts=Path('/usr/share/fonts/truetype/dejavu')
def tx(d,at,line,n=17,b=False,c='#273633'):d.text(at,line,fill=c,font=ImageFont.truetype(str(fonts/('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf')),n))
im=Image.new('RGB',(1490,890),'#f4f1eb');d=ImageDraw.Draw(im)
tx(d,(40,27),'DAY 2.5  /  РАЗРЕЗ БЕЗ ОКРАСКИ',20,True,'#756652')
tx(d,(40,64),'Роговица остаётся видимой в сечении',38,True)
tx(d,(40,125),'Плоскости зафиксированы до кандидата. Линии показывают пересечения треугольников, не отражения и не зазоры на глаз.',19)
for j,q in enumerate(manifest.values()):
    x=40+475*j; y=192
    qimg=Image.new('RGB',(442,510),'#e9e9e2');draw=ImageDraw.Draw(qimg)
    if q['axis']=='X':
        W=.064;cx=-.037;cy=.027; axes=[1,2]; dx='Y: назад →';dy='Z: вверх ↑'
    else:
        W=.126;cx=.0002;cy=-.036;axes=[0,1];dx='X →';dy='Y: назад ↑'
    scl=qimg.width/W
    def to2(v1,v2):return (qimg.width/2+(v1-cx)*scl,qimg.height/2-(v2-cy)*scl)
    for val in np.arange(-.14,.16,.005):
        px=to2(val,0)[0];py=to2(0,val)[1]
        draw.line((px,0,px,510),fill='#d3d8d1')
        draw.line((0,py,442,py),fill='#d3d8d1')
    for role in ['head','eye','cornea','iris','pupil']:
        for name,obj in q['objects'].items():
            if obj['role']!=role:continue
            for v1,v2 in obj['segments_xyz']:
                draw.line((*to2(v1[axes[0]],v1[axes[1]]),*to2(v2[axes[0]],v2[axes[1]])),fill=inks[role],width=3 if role=='head' else 4)
    tx(draw,(11,11),dy,15,True)
    tx(draw,(11,479),dx,15,True)
    draw.line((423-.01*scl,482,423,482),fill='#273633',width=2)
    tx(draw,(294,451),'0,010 ед. сцены',14,True)
    tx(d,(x,y),f'{q["axis"]} = {q["value"]:+.4f}  ·  '+('сагитталь' if q['axis']=='X' else 'горизонталь'),20,True)
    im.paste(qimg,(x,y+40))
for i,(role,text) in enumerate([('head','Лицо и край века'),('eye','Склера'),('cornea','Роговица'),('iris','Диафрагма радужки'),('pupil','Подложка зрачка')]):
    tx(d,(40+i*286,780),text,19,True,inks[role])
tx(d,(40,835),'Сценовые координаты, не измерения человека. Прозрачная поверхность не убиралась в этом контроле.',18)
im.save(a.out/'cuts.png')
