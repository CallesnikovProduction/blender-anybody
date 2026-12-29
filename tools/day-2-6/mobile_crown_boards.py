"""Phone review proof, using paired unaltered Blender renders and exact evaluated model slices."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--baseline',required=True,type=Path);p.add_argument('--candidate',required=True,type=Path)
p.add_argument('--top-baseline',required=True,type=Path);p.add_argument('--top-candidate',required=True,type=Path)
p.add_argument('--mesh-baseline',required=True,type=Path);p.add_argument('--mesh-candidate',required=True,type=Path)
p.add_argument('--label',default='Новый свод');p.add_argument('--out',required=True,type=Path)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
bg='#f4f0e9';ink='#252620';mut='#515d53';red='#8f422f';rule='#bbbbae'; mesh_bg='#293335';teal='#7bc3be';beige='#edb692'
def f(n,face='Sans'):return ImageFont.truetype('DejaVu'+face+'.ttf',n)
def init(num,title,lines,H):
 im=Image.new('RGB',(960,H),bg); d=ImageDraw.Draw(im)
 put(d,(32,20),f'HUMAN TO 3D  /  DAY 2.6  /  {num}',23,red)
 put(d,(30,62),title,47,ink,'Serif')
 for i,q in enumerate(lines):put(d,(32,133+i*34),q,25,mut)
 d.line((32,217,928,217),fill=rule,width=2)
 return im,d

def put(d,pos,s,n=25,color=ink,face='Sans'):
 font=f(n,face); assert pos[0]+font.getbbox(s)[2]<953,s;d.text(pos,s,font=font,fill=color)
def cols(d):
 put(d,(32,242),'F2  •  прежний свод',26,ink,'Sans-Bold')
 put(d,(490,242),a.label,26,red,'Sans-Bold')
def pair(im,d,left,right,take,title,y,w=438,h=420):
 put(d,(32,y-36),title,25,mut)
 sp=left/(take+'.camera.json');sq=right/(take+'.camera.json');assert sp.read_bytes()==sq.read_bytes(),take
 for j,source in enumerate((left,right)):
  q=Image.open(source/(take+'.png')).convert('RGB');q.thumbnail((w,h),Image.Resampling.LANCZOS)
  tile=Image.new('RGB',(w,h),'#4a4b4a');tile.paste(q,((w-q.width)//2,(h-q.height)//2));im.paste(tile,(32+j*458,y))
def footer(d,y,lines):
 d.line((32,y,928,y),fill=rule,width=2)
 for i,s in enumerate(lines):put(d,(32,y+21+i*35),s,23,mut)

def section(mesh,axis,u):
 arrays=np.load(mesh);V,F=arrays['v'],arrays['f']; T=V[F];r=T[:,:,axis]-u
 v=T[(r.min(axis=1)<=0)&(r.max(axis=1)>=0)]; result=[]
 for tr in v:
  cuts=[]
  for x,y in zip(tr,np.roll(tr,-1,axis=0)):
   x0,y0=float(x[axis]-u),float(y[axis]-u)
   if abs(x0)<1e-10:cuts.append(x)
   if x0*y0<0:cuts.append(x+(y-x)*(x0/(x0-y0)))
  points=[]
  for x in cuts:
   if all(np.linalg.norm(x-y)>1e-8 for y in points):points.append(x)
  if len(points)==2:result.append(points)
 return result

def grid(d,base,cand,rect,side):
 x,y,w,h=rect;d.rectangle((x,y,x+w,y+h),fill=mesh_bg)
 ax,q,label=(0,0.,'От лба к затылку') if side==0 else (1,.022,'От виска к виску')
 put(d,(x+16,y+12),label,25,'#edeae1','Sans-Bold'); hax=1-ax
 def xy(pt):return(x+w*.5+(pt[hax]-(.027 if ax==0 else 0))*2060,y+h-40-(pt[2]-.012)*1830)
 for n in range(-9,14):
  zx=np.zeros(3);zx[hax]=n*.01;x0=xy(zx)[0]
  if x+9<x0<x+w-9:d.line((x0,y+54,x0,y+h-14),fill='#3a4547',width=1)
  zx[2]=n*.01;y0=xy(zx)[1]
  if y+49<y0<y+h-14:d.line((x+10,y0,x+w-10,y0),fill='#3a4547',width=1)
 for root,col,stroke in ((base,beige,5),(cand,teal,3)):
  for key in ('face.npz','support.npz'):
   for P,Q in section(root/key,ax,q):
    p,s=xy(P),xy(Q)
    if all(x+7<xx<x+w-7 and y+52<yy<y+h-13 for xx,yy in (p,s)):d.line((*p,*s),fill=col,width=stroke)

im,d=init('01','Голова целиком',('Один масштаб и дневной свет в каждой паре.','Без волос, макияжа и направляющих.'),1875);cols(d)
for i,(k,l) in enumerate((('front_native','01  Анфас, дневной материал'),('neg90_day','02  Профиль −90°, нейтральный серый'),('pos45_native','03  Три четверти +45°, дневной материал'))):pair(im,d,a.baseline,a.candidate,k,l,335+475*i)
footer(d,1763,['Сравниваем верх головы; глаза и нижняя часть прежние.','Это исправление формы сетки, не проверка сходства.'])
im.save(a.out/'01-head-daylight.png')

im,d=init('02','Свод в разрезе',('Срезы сетки в одних и тех же мировых плоскостях.','Это геометрия модели, не мерки человека.'),1235)
for j in range(2):grid(d,a.mesh_baseline,a.mesh_candidate,(32+458*j,245,438,300),j)
for j,(col,title) in enumerate(((beige,'F2  •  прежний верх'),(teal,a.label))):
 x=32+458*j;d.rectangle((x,572,x+24,598),fill=col,outline='#50605f');put(d,(x+36,570),title,23)
pair(im,d,a.top_baseline,a.top_candidate,'zenith_day_clay','Почти строго сверху · тот же масштаб, отдельный стенд',679,438,438)
footer(d,1136,['Свод виден без причёски и смены экспозиции.','Индивидуальный затылок на исходных видах не открыт.'])
im.save(a.out/'02-vault-sections.png')

im,d=init('03','Трудный ракурс',('Верхний и задний свет не скрывают стык.','Сопоставлены одинаковые позы и экспозиция.'),1875);cols(d)
for i,(k,l) in enumerate((('rear_high_rake','01  Сзади и сверху: скользящий свет'),('upper_quarter_rake','02  Верхняя три четверти: тот же свет'),('pos90_day','03  Противоположный профиль +90°'))):pair(im,d,a.baseline,a.candidate,k,l,335+475*i)
footer(d,1763,['Не добавляли причёску, чтобы скрыть переход.','Старые версии доступны отдельно в том же файле.'])
im.save(a.out/'03-hardest-view.png')
