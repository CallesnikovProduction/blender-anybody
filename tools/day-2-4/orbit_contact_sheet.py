"""Model-only annotated inspection sheets; B / candidate only if their full take fingerprints match."""
from pathlib import Path
import argparse,json,math
from PIL import Image,ImageDraw,ImageFont
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--baseline',type=Path,required=True)
p.add_argument('--candidate',type=Path)
p.add_argument('--candidate-label',default='Кандидат')
p.add_argument('--out',type=Path,required=True)
p.add_argument('--takes',nargs='+')
a=p.parse_args()
views={
 'wide_front_soft':'Анфас · мягкий',
 'wide_front_rake':'Анфас · боковой',
 'wide_neg32_soft':'−32° · мягкий',
 'wide_pos32_soft':'+32° · мягкий',
 'wide_neg32_rake':'−32° · боковой',
 'wide_pos32_rake':'+32° · боковой',
 'tight_negX_soft':'Один глаз −X · мягкий',
 'tight_posX_soft':'Один глаз +X · мягкий',
 'tight_negX_rake':'Один глаз −X · боковой',
 'tight_posX_rake':'Один глаз +X · боковой',
 'profile_neg72_soft':'−72° · мягкий',
 'profile_pos72_soft':'+72° · мягкий',
 'profile_neg72_rake':'−72° · боковой',
 'profile_pos72_rake':'+72° · боковой',
 'wide_front_native':'Анфас · материал без косметических слоёв',
 'wide_neg32_native':'−32° · материал без косметических слоёв',
 'tight_negX_native':'Один глаз −X · материал',
 'tight_posX_native':'Один глаз +X · материал',
 'tight_negX_native_rake':'−X · материал / боковой',
 'tight_posX_native_rake':'+X · материал / боковой',
}
selected=a.takes or ['wide_front_soft','wide_front_rake','wide_neg32_soft','wide_pos32_soft','tight_negX_rake','tight_posX_rake','profile_neg72_soft','profile_pos72_soft','wide_front_native']
W=1620;pairs=[]; fon=Path('/usr/share/fonts/truetype/dejavu')
def tx(d,at,s,n=18,b=False,fill='#253834'):
 d.text(at,s,fill=fill,font=ImageFont.truetype(str(fon/('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf')),n))
def frame(D,n):
 key=json.loads((D/(n+'.camera.json')).read_text())
 im=Image.open(D/(n+'.png')).convert('RGB');px=np.asarray(im)
 assert im.size==(key['width'],key['height']),n
 assert px.std()>3 and px.max()>50,n
 return key['fingerprint_sha256'],im
for n in selected:
 k,im=frame(a.baseline,n)
 if a.candidate:
  k2,im2=frame(a.candidate,n)
  if k!=k2:raise ValueError(f'Cannot compare: different fixture fingerprints for {n}')
  pairs.append((views[n],[im,im2]))
 else:pairs.append((views[n],[im]))
cols=1 if a.candidate else 3;rows=math.ceil(len(pairs)/cols)
H=190+rows*(420 if a.candidate else 335)
image=Image.new('RGB',(W,H),'#f4f1eb')
d=ImageDraw.Draw(image)
tx(d,(43,22),'DAY 2.4  /  КОНТРОЛЬ ВЕК И ГЛАЗА',20,True,'#756652')
tx(d,(43,55),'Одна неподвижная установка:  B и '+a.candidate_label if a.candidate else 'Веки и глазные вставки в исходной модели B',36,True)
tx(d,(43,112),'Серый режим показывает форму. Цветной — исходные материалы без геометрии макияжа, бровей и ресниц.',19)
for i,(label,imgs) in enumerate(pairs):
 x=43+(i%cols)*517; y=172+(i//cols)*(420 if a.candidate else 335)
 tx(d,(x,y),label,20,True)
 for j,im in enumerate(imgs):
  maxw=(745 if a.candidate else 497);maxh=(345 if a.candidate else 278)
  tx(d,(x+j*790,y+29),'B' if j==0 else a.candidate_label,16,True)
  top=y+52; u=x+j*790
  d.rectangle((u,top,u+maxw,top+maxh),fill='#39464b')
  k=min(maxw/im.width,maxh/im.height);im=im.resize((round(im.width*k),round(im.height*k)),Image.Resampling.LANCZOS)
  image.paste(im,(u+(maxw-im.width)//2,top+(maxh-im.height)//2))
a.out.parent.mkdir(parents=True,exist_ok=True)
image.save(a.out)
