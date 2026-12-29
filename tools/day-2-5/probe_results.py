"""Summarize synthetic matched F2/F3 images. Prespecified view-centered windows, no person images."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np,json,sys
x=Path(sys.argv[1]); output=Path(sys.argv[2]); output.mkdir(parents=True,exist_ok=True)
views=[('wide_front','Анфас',(61,126,502,222)),('eye_neg63','−63°',(218,131,401,229)),('profile_pos72','+72°',(191,130,374,228))]
lights=[('rake','Ключ слева'),('rake-right','Ключ справа')]
def font(s):return ImageFont.truetype('DejaVuSans.ttf',s)
def draw(x,y,s,fs=23,fill='#252922'):d.text((x,y),s,font=font(fs),fill=fill)
im=Image.new('RGB',(960,1130),'#f4f0e9');d=ImageDraw.Draw(im)
draw(31,20,'HUMAN TO 3D  /  DAY 2.5  /  ОПТИЧЕСКАЯ ПРОБА',22,'#8f422f')
draw(31,68,'Проверка задней границы роговицы',42)
draw(31,134,'F2: воздух; F3: приближение водной границы. Сетки одинаковые.',24)
draw(31,171,'Блик меняется, но радужка в косых видах не восстановилась.',24,'#59635a')
pairs={}
for i,(view,title,crop) in enumerate(views):
 y0=220+i*271; draw(34,y0,title,28,'#8f422f')
 for j,(light,text) in enumerate(lights):
  st=view+'_'+light; y=y0+40+j*117; draw(34,y,text,19)
  ds=[x/v for v in ('F2','F3')];e=[p/(st+'.camera.json') for p in ds];assert e[0].read_bytes()==e[1].read_bytes()
  for k,o in enumerate(ds):
   source=Image.open(o/(st+'.png')).convert('RGB');pic=source.crop(crop);w,h=pic.size
   if i>0:pic=pic.resize((w*2,h*2),Image.Resampling.LANCZOS);pic.thumbnail((400,83),Image.Resampling.LANCZOS)
   left=150+k*385; draw(left,y,f'F{k+2}',20)
   if i==0:pic.thumbnail((300,81),Image.Resampling.LANCZOS)
   im.paste(pic,(left+42,y+12))
  a,b=[np.array(Image.open(o/(st+'.png')).convert('RGB')).astype(np.int16) for o in ds]
  delta=np.abs(b-a);x0,y1,x1,y2=crop; diff=delta[y1:y2,x0:x1,:].max(axis=2);assert diff.size
  assert json.loads(e[0].read_text())['style']['samples']==64
  pairs[st]={'camera_light_samples_sidecars_equal':True,'rgb_changed_pixels_full':int((delta.max(axis=2)>0).sum()),'fixed_window_count_gt12_of_255':int((diff>12).sum()),'fixed_window_pixels':int(diff.size),'fixed_window_mean_rgb_absolute_delta':round(float(delta[y1:y2,x0:x1,:].mean()),3)}
d.line((34,1052,926,1052),fill='#b9b8a9',width=2)
draw(34,1068,'64 spp • неизменная экспозиция • F3 не вошёл в модель',21,'#59635a')
im.save(output/'F3-optical-test.png')
report={'samples':64,'rgb_diff_not_perceptual_score':True,'paired_views':pairs,**json.loads((x/'posterior-medium.json').read_text()),'decision':'held out; no robust oblique iris recovery in matched six takes'}
(output/'F3-optical-test.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
