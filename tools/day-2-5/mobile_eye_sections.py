"""Model-only mobile diagram. Uses exact Blender triangle-plane intersections and a native render."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,sys
source,macro,out=map(Path,sys.argv[1:]);data=json.loads(source.read_text())
bg='#f4f0e9'; ink='#242620'; mute='#535d54'; red='#8f422f'; grid='#343c3e'
palette={'head':('#cc9e83','Край века и кожа'),'eye':('#7cbccb','Объём склеры'),'cornea':('#b7e5df','Замкнутая роговица'),
         'iris':('#f5b064','Радужка, отдельное кольцо'),'pupil':('#cfa4db','Задняя стенка за зрачком')}
im=Image.new('RGB',(960,1590),bg);d=ImageDraw.Draw(im)
def text(at,value,n=27,face='Sans',c=ink):
 d.text(at,value,font=ImageFont.truetype('DejaVu'+face+'.ttf',n),fill=c)
text((31,20),'HUMAN TO 3D  /  DAY 2.5  /  02',23,c=red)
text((30,63),'Из чего теперь собран глаз',46,'Serif')
text((32,137),'Разрезы по сетке, а не обводка фотографии.',23,c=mute)
text((32,169),'Толщина и размеры относятся только к модели.',23,c=mute)
d.line((32,216,928,216),fill='#bbbbae',width=2)
q=Image.open(macro).convert('RGB');q.thumbnail((896,320),Image.Resampling.LANCZOS)
tile=Image.new('RGB',(896,320),'#4e5150');tile.paste(q,((896-q.width)//2,(320-q.height)//2));im.paste(tile,(32,245))
text((32,586),'Проверочный оптический рендер, Blender Cycles',24,c=mute)
for j,n in enumerate(('sagital_negX','sagital_posX')):
 box=(32+j*454,670,470+j*454,1095);d.rectangle(box,fill='#293335')
 tag='Срез X−' if j==0 else 'Срез X+'
 text((box[0]+15,box[1]+13),tag,25,'Sans-Bold','#f0eee6')
 ox=box[0]+22;oy=box[1]+383; sc=10.6
 def px(v):
  return (ox+(v[1]*1000+51)*sc,oy-(v[2]*1000-13)*sc)
 for gy in range(-50,-13,5):
  x=ox+(gy+51)*sc;d.line((x,box[1]+69,x,box[1]+383),fill=grid,width=1)
 for gz in range(13,44,5):
  y=oy-(gz-13)*sc;d.line((box[0]+22,y,box[2]-22,y),fill=grid,width=1)
 item=data['sections'][n]
 for role in palette:
  for obj,v in item['objects'].items():
   if v['role']!=role or (role=='head' and not obj.startswith('F25 | Face')):continue
   for segment in v['segments_xyz']:
    a,b=[px(x) for x in segment]
    if all(box[0]+8<=x<=box[2]-8 and box[1]+59<=y<=box[3]-32 for x,y in (a,b)):
     d.line((*a,*b),fill=palette[role][0],width=3)
 text((box[0]+15,box[3]-43),'Вперёд ←    → назад',18,c='#e1ddd2')
for j,(name,(color,label)) in enumerate(palette.items()):
 x=32+(j%2)*452;y=1128+(j//2)*54
 d.rectangle((x,y+3,x+27,y+23),fill=color,outline='#3e4543')
 text((x+44,y),label,22)
d.line((32,1313,928,1313),fill='#bbbbae',width=2)
text((32,1334),'Зрачок больше не окрашенная точка:',29,'Sans-Bold')
text((32,1388),'в радужке есть отверстие, за ним отдельная глубина.',23,c=mute)
text((32,1424),'В подтверждённых видах веко опирается на поверхность.',23,c=mute)
text((32,1460),'Задняя часть и цвет — технические допущения.',23,c=mute)
im.save(out)
