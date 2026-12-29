"""Combine three original Blender mode renders, including identical spatial eye crops."""
import sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path(sys.argv[1]);out=Path(sys.argv[2]); bg='#f3f0e9';fg='#222621';accent='#824132'
im=Image.new('RGB',(1260,870),bg);d=ImageDraw.Draw(im)
def text(at,value,n,f='DejaVuSans',color=fg):d.text(at,value,font=ImageFont.truetype(f+'.ttf',n),fill=color)
text((30,18),'HUMAN TO 3D    /    DAY 2.2    /    D2B',17,color=accent);text((30,56),'Три исходных режима внешности',37,'DejaVuSerif');text((30,116),'Одна камера и один свет. Волосы и вставки глаз присутствуют во всех трёх режимах.',20)
for i,(k,sub) in enumerate([('Reference D','Полный слой косметики D'),('Bare S2','Без декоративных слоёв D'),('Lashes + root liner','Ресницы и прикорневой контур')]):
 x=30+i*410;q=Image.open(p/('mode-%d.png'%(i+1))).convert('RGB');im.paste(q,(x,174));text((x,629),k,23,'DejaVuSans-Bold');text((x,667),sub,17);crop=q.crop((121,161,281,199)).resize((380,91),Image.Resampling.LANCZOS);im.paste(crop,(x,710))
text((30,824),'Внизу один и тот же увеличенный фрагмент. Bare S2 не означает «без волос» или «без глаз».',17,color='#525a50');im.save(out)
