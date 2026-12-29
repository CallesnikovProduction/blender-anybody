"""Section-model mesh intersections at immutable world planes, headless Blender; RGB PNG is a plot, not a render."""
import argparse,sys,json
from pathlib import Path
import bpy
import numpy as np
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,required=True);p.add_argument('--presets',type=Path,required=True)
sel=p.add_mutually_exclusive_group(required=True);sel.add_argument('--scene');sel.add_argument('--scene-index',type=int)
p.add_argument('--face',required=True);p.add_argument('--head',nargs='*',default=[]);p.add_argument('--eye',nargs='+',required=True);p.add_argument('--optical',nargs='*',default=[])
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);a.out.mkdir(exist_ok=True,parents=True)
s=bpy.data.scenes[a.scene] if a.scene else next(x for x in bpy.data.scenes if x.name.startswith(f'{a.scene_index:02d} |'))
bpy.context.window.scene=s; deps=bpy.context.evaluated_depsgraph_get()
p=json.loads(a.presets.read_text())
meta={'schema':'orbit-section-v1','scene':s.name,'section_coordinates':'Absolute world XYZ model scene units; no reference measurements','sections':{}}
geoms={}
groups={'Head':[a.face,*a.head],'Eye':a.eye,'Optical':a.optical}
for typ,entries in groups.items():
 for name in entries:
  o=s.objects[name].evaluated_get(deps);m=o.to_mesh()
  try:
   m.calc_loop_triangles()
   V=np.asarray([tuple(o.matrix_world@v.co) for v in m.vertices]);T=np.asarray([tuple(f.vertices) for f in m.loop_triangles])
   geoms[name]=(typ,V[T])
  finally:o.to_mesh_clear()
def intersect(tris,k,t):
 Z=tris[:,:,k]-t;clip=(Z.min(axis=1)<=0)&(Z.max(axis=1)>=0)
 seg=[]
 for tri,d in zip(tris[clip],Z[clip]):
  pts=[]
  for i in range(3):
   j=(i+1)%3
   if abs(d[i])<1e-10: pts.append(tri[i])
   if d[i]*d[j]<0:pts.append(tri[i]+d[i]/(d[i]-d[j])*(tri[j]-tri[i]))
  if len(pts)>=2 and np.linalg.norm(pts[0]-pts[1])>1e-10:
   seg.append([pts[0].tolist(),pts[1].tolist()])
 return seg
for row in p['sections']:
 diag={}
 for k,(g,T) in geoms.items():
  diag[k]={'role':g,'segments':intersect(T,'XYZ'.index(row['axis']),row['value'])}
 meta['sections'][row['id']]={**row,'plot_axes':(['Y','Z'] if row['axis']=='X' else ['X','Y']),'objects':diag}
(a.out/'sections.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False))
C={'Head':'#433731','Eye':'#007778','Optical':'#ae6233'}
regular=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf');bold=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')
def tx(draw,xy,s,n=18,b=False,fill='#263834'):
 draw.text(xy,s,fill=fill,font=ImageFont.truetype(str(bold if b else regular),n))
page=Image.new('RGB',(1400,669),'#f4f1eb');dr=ImageDraw.Draw(page)
tx(dr,(34,24),'DAY 2.4  /  ФИКСИРОВАННЫЕ СЕЧЕНИЯ ОРБИТ',19,True,'#756652')
tx(dr,(34,55),'Пересечения треугольников, без камеры и косметики',31,True)
sizes=[]
for i,row in enumerate(meta['sections'].values()):
  x=34+447*i; y=138
  tx(dr,(x,y),f"{row['axis']} = {row['value']:+.4f}",22,True)
  cl=Image.new('RGB',(414,392),'#e7e5df');d=ImageDraw.Draw(cl);k=[ 'XYZ'.index(v) for v in row['plot_axes'] ]
  if row['axis']=='X':
   # Same square scene-unit plot for both model sides; anterior left, superior up.
   ctr=(-.037,.028);sp=.064
   xlabel='Y / назад →'; ylabel='Z / вверх ↑'
  else:
   ctr=(.0002,-.035);sp=.104
   xlabel='X / +X →'; ylabel='Y / назад ↑'
  def pix(pt):return (cl.width/2+(pt[0]-ctr[0])*cl.height/sp,cl.height/2-(pt[1]-ctr[1])*cl.height/sp)
  for sx in np.arange(-.11,.12,.005):
   kx=pix((sx,0))[0];d.line((kx,0,kx,cl.height),fill='#d5d9d4')
  for sy in np.arange(-.11,.12,.005):
   ky=pix((0,sy))[1];d.line((0,ky,cl.width,ky),fill='#d5d9d4')
  for o in row['objects'].values():
   for a0,b0 in o['segments']:
    aa=pix(tuple(a0[q] for q in k));bb=pix(tuple(b0[q] for q in k))
    d.line((*aa,*bb),fill=C[o['role']],width=3 if o['role']=='Head' else 4)
  tx(d,(10,10),ylabel,14,True);tx(d,(13,cl.height-28),xlabel,14,True)
  clw=cl.height*.010/sp;d.line((cl.width-clw-17,cl.height-20,cl.width-17,cl.height-20),fill='#263834',width=2)
  tx(d,(cl.width-125,cl.height-47),'0,010 ед. сц.',12,True)
  page.paste(cl,(x,y+41))
tx(dr,(34,592),'Голова и веки',17,True,C['Head']);tx(dr,(254,592),'Глазная геометрия',17,True,C['Eye']);tx(dr,(522,592),'Прозрачная оптика (если есть)',17,True,C['Optical'])
tx(dr,(34,631),'Плоскости и масштаб относятся только к модели, не к измерениям человека.',17)
page.save(a.out/'sections.png')
