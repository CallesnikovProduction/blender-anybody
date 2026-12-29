"""Compose only actual Blender renders supplied by callers. Typography does not alter image pixels."""
from PIL import Image,ImageDraw,ImageFont,ImageOps
from pathlib import Path
import argparse
p=argparse.ArgumentParser();p.add_argument('--structure',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--variant-a',type=Path,required=True);p.add_argument('--variant-b',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
BG='#f3f0e9'; INK='#222621'; MUT='#525a50'; ACC='#824132'
def font(sz,serif=False,bold=False):
 fam='DejaVuSerif' if serif else 'DejaVuSans'
 return ImageFont.truetype(fam+('-Bold' if bold else '')+'.ttf',sz)
def txt(d,xy,string,size=20,color=INK,**k):d.text(xy,string,font=font(size,**k),fill=color)
def head(im,k,t,st):
 d=ImageDraw.Draw(im);w=im.width
 txt(d,(34,22),'HUMAN TO 3D    /    DAY 2.2',16,ACC,bold=True);txt(d,(w-128,22),k,16,ACC,bold=True)
 txt(d,(32,58),t,41,serif=True);txt(d,(34,125),st,19,MUT);d.line((34,167,w-34,167),fill='#b4b6a9',width=1)
 return d
def paste(im,path,xy,size):
 q=Image.open(path).convert('RGB');q.thumbnail(size,Image.Resampling.LANCZOS);bg=Image.new('RGB',size,(81,86,87));bg.paste(q,((size[0]-q.width)//2,(size[1]-q.height)//2));im.paste(bg,xy)
def foot(im,s):
 d=ImageDraw.Draw(im); y=im.height-47;d.line((34,y-12,im.width-34,y-12),fill='#b4b6a9');txt(d,(34,y),s,17,MUT)
im=Image.new('RGB',(1490,777),BG); d=head(im,'01 / 03','Что находится под волосами','Один и тот же поворот камеры. Слева направо: исходный образ, объём без косметики, сетка и конструкция.')
for i,(f,title,sub) in enumerate([('portrait','01   Портрет D2B','Волосы, макияж и цвет'),('bare','02   Форма D2B','Серый материал, без волос'),('wire','03   Стыки и сетка','Маска лица / череп / шея'),('guides','04   HEAD_GUIDES','Сечения и ориентиры')]):
 x=34+i*360;paste(im,a.structure/(f+'.png'),(x,195),(340,390));txt(d,(x,609),title,25,bold=True);txt(d,(x,652),sub,17,MUT)
foot(im,'Каркас отключаемый. Фиолетовые опоры затылка, ушей и входа шеи условны: это не измерения человека.');im.save(a.out/'01-structure.png')
im=Image.new('RGB',(1520,988),BG);d=head(im,'02 / 03','Серая форма при повороте','Сверху исходная D2B, снизу B. Одно разрешение, ортокамера и свет на каждую пару. Вставки глаз убраны для проверки оболочки.')
for i,(f,title) in enumerate([('m90','−90°   профиль'),('m45','−45°   три четверти'),('front','0°   анфас'),('p45','+45°   три четверти'),('p90','+90°   профиль')]):
 x=34+293*i;paste(im,a.baseline/(f+'.png'),(x,246),(279,279));paste(im,a.variant_b/(f+'.png'),(x,607),(279,279));txt(d,(x,198),title,20,bold=True)
txt(d,(34,538),'D2B    /    исходные оболочки',17,MUT);txt(d,(34,899),'B    /    непрерывный переход черепа в шею',17,ACC)
foot(im,'Лицевые вершины в сравнении D2B → B идентичны. Изменение контура под головой не доказывает портретное сходство.');im.save(a.out/'02-turntable.png')
im=Image.new('RGB',(1440,1120),BG);d=head(im,'03 / 03','Где стык выдавал сборку','Верхний ряд: снизу при боковом свете. Нижний: соседний профиль при мягком свете. Без волос, ретуши и маски на силуэте.')
for i,(root,lab,desc) in enumerate([(a.baseline,'D2B  /  исходник','Шея заканчивается плоским кольцом.'),(a.variant_a,'A  /  пересечение','Срез спрятан; осталась явная кромка.'),(a.variant_b,'B  /  связанная сетка','Непрерывный стык; угол шеи условен.')]):
 x=34+i*463
 for j,f in enumerate(['hard','p90']):
  # identical pixel crop for all three variants (no local warp).
  q=Image.open(root/(f+'.png')).convert('RGB');w,h=q.size
  box=(round(.12*w),round(.39*h),round(.89*w),round(.99*h))
  q=q.crop(box).resize((432,337),Image.Resampling.LANCZOS);im.paste(q,(x,243+j*399))
 txt(d,(x,195),lab,25,bold=True);txt(d,(x,1002),desc,16,MUT)
foot(im,'B убирает вставную кромку. На профиле под подбородком теряется резкость перехода. Нужен боковой снимок без волос у шеи.');im.save(a.out/'03-hardest-view.png')
