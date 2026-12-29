"""Phone-format model-only proof sheets for a portrait and ocular stress views.
Requires same pose, camera, lighting, and sampling sidecar bytes within each pair.
This combines native RGB images; it does not retouch, recolor, or overlay photography.
"""
import argparse,json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--baseline',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
p.add_argument('--label',default='I  •  новый глазной узел');p.add_argument('--result-note',default='На скользящем угле радужка частично скрыта.')
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
cream='#f4f0e9';dark='#252620';green='#535e53';rust='#984b35';rule='#bebcb0';frame='#4b4b49'; takeproof={}
def txt(d,x,y,s,n=25,c=dark,face='Sans'):
 f=ImageFont.truetype('DejaVu'+face+'.ttf',n);assert x+f.getbbox(s)[2]<953,s;d.text((x,y),s,font=f,fill=c)
def open_board(number,title,sub,h):
 im=Image.new('RGB',(960,h),cream);d=ImageDraw.Draw(im)
 txt(d,30,21,f'HUMAN TO 3D  /  DAY 2.8  /  {number}',23,rust)
 txt(d,30,63,title,47,dark,'Serif')
 for i,l in enumerate(sub):txt(d,32,137+35*i,l,25,green)
 d.line((32,217,928,217),fill=rule,width=2)
 txt(d,32,242,'H  •  прежняя оптика',27,dark,'Sans-Bold');txt(d,490,242,a.label,27,rust,'Sans-Bold');return im,d

def paste(im,path,x,y,h):
 rgb=Image.open(path).convert('RGB');size=rgb.size;rgb.thumbnail((438,h),Image.Resampling.LANCZOS)
 tile=Image.new('RGB',(438,h),frame);tile.paste(rgb,((438-rgb.width)//2,(h-rgb.height)//2));im.paste(tile,(x,y));return size

def cmp(im,d,tag,label,y,h):
 txt(d,32,y-36,label,25,green)
 sa,sb=[(r/(tag+'.camera.json')).read_bytes() for r in (a.baseline,a.candidate)];assert sa==sb,tag
 s0,s1=[paste(im,src/(tag+'.png'),32+i*458,y,h) for i,src in enumerate((a.baseline,a.candidate))];assert s0==s1
 takeproof[tag]={'sidecar_equal':True,'size':s0,'sha256_sidecar':hashlib.sha256(sa).hexdigest()}

def foot(d,y,lines):
 d.line((32,y,928,y),fill=rule,width=2)
 for i,line in enumerate(lines):txt(d,32,y+20+i*35,line,23,green)

def save(im,name):
 file=a.out/name;im.save(file);assert not Image.open(file).info

im,d=open_board('01','Голова при дневном свете',('Анфас и две три четверти в одном свете.','Никаких волос, макияжа и фото-проекций.'),1840)
for i,(tag,l) in enumerate((('13_head_front_window','01  Анфас'),('14_head_neg35_window','02  Три четверти −35°'),('15_head_pos35_window','03  Три четверти +35°'))):cmp(im,d,tag,l,325+468*i,418)
foot(d,1722,('Оболочка глаза видна в контексте всей головы.','Внешность и цвет радужки не считаются подтверждёнными.'));save(im,'01-head-daylight.png')

im,d=open_board('02','Веки и глубина глаза',('Камера, экспозиция и свет совпадают в каждой паре.','Зрачок различаем отдельно от светлого отражения.'),1510)
for i,(tag,l) in enumerate((('03_eyes_front_window_left','01  Анфас, рассеянное окно'),('07_eyes_neg35_window_left','02  Ближний и дальний глаз · −35°'),('08_eyes_pos35_window_left','03  Ближний и дальний глаз · +35°'))):cmp(im,d,tag,l,326+353*i,293)
foot(d,1373,('Контур века и форма лица остаются прежними.','Радужка нейтральная: это не измеренный цвет человека.'));save(im,'02-aperture-and-gaze.png')

im,d=open_board('03','Скользящие ракурсы',('Проверяем, где заканчивается действие стекла','и начинается геометрическое перекрытие.'),1750)
for i,(tag,l) in enumerate((('01_pos72_window_left','01  +72° · ближний глаз'),('02_neg63_window_left','02  −63° · противоположная сторона'))):cmp(im,d,tag,l,326+i*361,300)
txt(d,32,1055,'03  Новый вариант: переносим окно, не камеру.',25,green)
for tag,x,label in (('03_eyes_front_window_left',32,'Окно слева'),('04_eyes_front_window_right',490,'Окно справа')):
 txt(d,x,1102,label,23,rust);paste(im,a.candidate/(tag+'.png'),x,1140,294)
foot(d,1471,('Блик меняется вместе с окном, а не рисуется на глазу.',a.result_note));save(im,'03-hard-angles-and-light.png')
(a.out/'paired-ocular-plates.json').write_text(json.dumps(takeproof,indent=2,ensure_ascii=False)+'\n')
