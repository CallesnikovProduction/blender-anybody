"""Model-only proof sheets from native scene renders. No retouch, grade, or reference overlay."""
import argparse
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--baseline',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True)
p.add_argument('--out',type=Path,required=True);p.add_argument('--label',default='H  •  лицо и взгляд')
p.add_argument('--eyes-note',default='Скользящий угол всё ещё ограничивает читаемость радужки.')
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
cream='#f4f0e9';dark='#252720';green='#545e54';rust='#944733';rule='#c5c0b2';frame='#4b4c4b'
def font(n,face='Sans'):return ImageFont.truetype('DejaVu'+face+'.ttf',n)
def txt(d,x,y,s,n=26,c=dark,face='Sans'):
 f=font(n,face);assert x+f.getbbox(s)[2]<952,s;d.text((x,y),s,font=f,fill=c)
def template(no,title,sub,H):
 image=Image.new('RGB',(960,H),cream);d=ImageDraw.Draw(image)
 txt(d,32,23,f'HUMAN TO 3D  /  DAY 2.7  /  {no}',23,rust)
 txt(d,30,65,title,50,dark,'Serif')
 for i,s in enumerate(sub):txt(d,32,141+i*35,s,25,green)
 d.line((32,220,928,220),fill=rule,width=2);return image,d

def heads(d):
 txt(d,32,242,'G1  •  прежняя версия',27,dark,'Sans-Bold')
 txt(d,490,242,a.label,27,rust,'Sans-Bold')
def pimg(image,where,path,size):
 actual=Image.open(path).convert('RGB');actual.thumbnail(size,Image.Resampling.LANCZOS)
 tile=Image.new('RGB',size,frame);tile.paste(actual,((size[0]-actual.width)//2,(size[1]-actual.height)//2));image.paste(tile,where)
def comparison(i,d,key,title,y,h):
 txt(d,32,y-36,title,25,green)
 p0=a.baseline/(key+'.camera.json');p1=a.candidate/(key+'.camera.json');assert p0.read_bytes()==p1.read_bytes(),key
 for n,src in enumerate((a.baseline,a.candidate)):pimg(i,(32+458*n,y),src/(key+'.png'),(438,h))
def foot(d,y,lines):
 d.line((32,y,928,y),fill=rule,width=2)
 for i,s in enumerate(lines):txt(d,32,y+21+i*35,s,23,green)

im,d=template('01','Лицо при дневном свете',('Тот же свет, камера и масштаб внутри каждой пары.','Без проекции фото, макияжа и волос.'),1850);heads(d)
for i,(name,label) in enumerate((('01_head_front_window','01  Анфас'),('07_head_neg35_window','02  Три четверти −35°'),('09_head_pos35_window','03  Три четверти +35°'))):
 comparison(im,d,name,label,325+469*i,419)
foot(d,1727,('Свод головы и наружные веки — прежняя форма.','Это материал и постановка взгляда, не оценка сходства.'));im.save(a.out/'01-head-daylight.png')

im,d=template('02','Кожа, губы и веки',('Рассеянный и жёсткий свет показывают поверхность.','Никаких запечённых теней и наклеенных бликов.'),1520);heads(d)
for i,(name,label) in enumerate((('03_mouth_cheek_window','01  Губы и щёки · обычный свет'),('04_mouth_cheek_hard_negX','02  Тот же фрагмент · жёсткий боковой свет'),('11_eyes_front_window','03  Край век и радужка · обычный свет'))):
 comparison(im,d,name,label,325+359*i,302)
foot(d,1371,('Неровности рассчитаны процедурно, без изменения силуэта.','Цвет не выдаём за достоверный оттенок человека.'));im.save(a.out/'02-surface-detail.png')

im,d=template('03','Взгляд в трудном свете',('Одинаковые поза и экспозиция для пары.','Сохраняем даже те ракурсы, где радужка теряется.'),1790);heads(d)
for i,(name,label) in enumerate((('12_eye_neg63_hard_negX','01  Взгляд под −63°'),('14_eye_pos72_hard_posX','02  Взгляд под +72°'))):
 comparison(im,d,name,label,329+355*i,300)
txt(d,32,1064,'03  Та же камера и поза. Меняем сторону света.',25,green)
for name,x,label in (('05_eyes_front_hard_negX',32,'Ключ слева'),('06_eyes_front_hard_posX',490,'Ключ справа')):
 txt(d,x,1120,label,23,rust);pimg(im,(x,1160),a.candidate/(name+'.png'),(438,317))
foot(d,1551,('Проверяем реакцию блика на смену света, не рисунок.',a.eyes_note));im.save(a.out/'03-gaze-hard-light.png')
