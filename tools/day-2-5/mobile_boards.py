"""Blender-only, portrait-format proof boards. Explicitly takes generated renders, no media or reference input."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import argparse
p=argparse.ArgumentParser()
p.add_argument('--base',type=Path,required=True);p.add_argument('--final',type=Path,required=True)
p.add_argument('--case',choices=('whole','hard'),required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--label',default='F')
a=p.parse_args()
bg='#f4f0e9';ink='#252620';mut='#515d53';red='#8f422f';rule='#bbbbae'
def f(n,face='Sans'):
 return ImageFont.truetype('DejaVu'+face+'.ttf',n)
def text(d,at,line,n=27,face='Sans',c=ink):
 d.text(at,line,font=f(n,face),fill=c)
def paste(im,path,xy,size):
 q=Image.open(path).convert('RGB');q.thumbnail(size,Image.Resampling.LANCZOS)
 tile=Image.new('RGB',size,'#4e5150');tile.paste(q,((size[0]-q.width)//2,(size[1]-q.height)//2));im.paste(tile,xy)
def actual(dir,t):
 file=dir/(t+'.png')
 if not file.is_file():raise ValueError(f'Missing a genuine Blender take: {file.name}')
 return file
if a.case=='whole':
 im=Image.new('RGB',(960,1860),bg); d=ImageDraw.Draw(im)
 text(d,(31,20),'HUMAN TO 3D  /  DAY 2.5  /  01',23,c=red)
 text(d,(30,65),'Голова при дневном свете',48,'Serif')
 text(d,(32,137),'Один свет и масштаб для каждой пары.',24,c=mut)
 text(d,(32,171),'Без макияжа, бровей и волос.',24,c=mut)
 d.line((32,217,928,217),fill=rule,width=2)
 text(d,(32,243),'B  •  прежний мастер',27,'Sans-Bold')
 text(d,(490,243),a.label+'  •  новая сборка',27,'Sans-Bold',red)
 views=[('head_front_day_optical','01  Анфас'),('head_neg45_day_optical','02  Три четверти, −45°'),('head_pos45_day_optical','03  Три четверти, +45°')]
 for j,(take,label) in enumerate(views):
  y=329+j*475;text(d,(32,y-37),label,25,c=mut)
  for i,dir in enumerate((a.base,a.final)):paste(im,actual(dir,take),(32+i*458,y),(438,415))
 d.line((32,1741,928,1741),fill=rule,width=2)
 text(d,(32,1764),'Новая конструкция глаза видна на всей голове.',24,c=mut)
 text(d,(32,1801),'Это не подтверждение индивидуального сходства.',24,c=mut)
else:
 im=Image.new('RGB',(960,1710),bg);d=ImageDraw.Draw(im)
 text(d,(31,20),'HUMAN TO 3D  /  DAY 2.5  /  03',23,c=red)
 text(d,(30,65),'Трудный ракурс',50,'Serif')
 text(d,(32,137),'Скользящий свет, почти профиль.',24,c=mut)
 text(d,(32,171),'Смотрим на край века и радужку без макияжа.',24,c=mut)
 d.line((32,217,928,217),fill=rule,width=2)
 text(d,(32,241),'B  •  прежний мастер',27,'Sans-Bold')
 text(d,(490,241),a.label+'  •  новая сборка',27,'Sans-Bold',red)
 views=[('eye_neg63_graze_optical','01  −63° · рабочий объём глаз'),('eye_pos72_graze_optical','02  +72° · читаемость внутренней кромки'),('head_neg90_day_clay','03  −90° · силуэт, дневной серый')]
 for j,(take,label) in enumerate(views):
  y=328+j*420;text(d,(32,y-37),label,24,c=mut)
  for i,dir in enumerate((a.base,a.final)):paste(im,actual(dir,take),(32+i*458,y),(438,348))
 d.line((32,1551,928,1551),fill=rule,width=2)
 text(d,(32,1574),'На −63° ещё видна светлая кромка;',22,c=mut)
 text(d,(32,1608),'на +72° радужка всё ещё теряет читаемость.',22,c=mut)
a.output.parent.mkdir(parents=True,exist_ok=True)
im.save(a.output)
