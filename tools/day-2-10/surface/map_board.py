from pathlib import Path
import json,sys
import numpy as np
from PIL import Image, ImageDraw
P=Path(sys.argv[1])
d=json.loads((P/'summary.json').read_text());palette={'unsampled':(15,16,19),'none':(5,5,9),'skin':(86,80,75),'sclera':(213,223,219),'iris':(235,155,65),'pupil':(26,37,67),'iris_root':(166,211,190),'outer_cornea':(102,182,196),'before_back_sclera':(222,81,182),'after_back_sclera':(54,196,125),'before_back_skin':(95,75,110),'after_back_skin':(88,83,78),'before_back_iris':(228,110,66),'after_back_iris':(235,155,65),'before_back_pupil':(38,38,72),'after_back_pupil':(26,37,67),'TIR_back':(236,66,63),'no_back':(243,226,83),'nonfront':(172,172,75),'TIR_front':(220,30,33)}
pal=np.array([palette.get(k,(95,49,24)) for k in d['class_names']],dtype=np.uint8)
titles=('First geometry','No cornea / straight','Glass / no bending','A / actual Snell')
def board(modes,name):
 w,h=262,118;hh=24+(h+25)*len(modes)+55
 out=Image.new('RGB',(4*w,hh),(25,26,28));dr=ImageDraw.Draw(out)
 for i,v in enumerate(titles):dr.text((i*w+6,5),v,fill='white')
 for row,mode in enumerate(modes):
  j=d['rows'][mode];ww,he,x0,y0,x1,y1=j['bounds'];a=np.load(P/(mode+'.npz'))['class_maps'][:,y0:y1:d['step'],x0:x1:d['step']]
  opt=j['pose'];text=f"{opt['az']:+g} deg, pitch {opt['el']} | native raster stride {d['step']}"
  y=24+row*(h+25);dr.text((6,y+3),text,fill='white')
  if mode.startswith('eye_'):
   # Uniform camera-centred project crop in pixels (relative to exact native raster).
   box=(134,97,320,191)
  else:box=(52,127,515,207)
  a0,b0,a1,b1=[int(round((v-origin)/d['step'])) for v,origin in zip(box,(x0,y0,x0,y0))]
  a=a[:,max(0,b0):b1,max(0,a0):a1]
  for i,q in enumerate(a):
   im=Image.fromarray(pal[q]);im.thumbnail((w-10,h-4))
   # Nearest scale to inspect sample IDs; no interpolation of tissue class.
   rat=min((w-10)/im.width,(h-4)/im.height);im=im.resize((round(im.width*rat),round(im.height*rat)),Image.Resampling.NEAREST)
   out.paste(im,(i*w+(w-im.width)//2,y+20))
 legend=[('direct sclera','sclera'),('iris','iris'),('pupil','pupil'),('cornea','outer_cornea'),('sclera before BACK','before_back_sclera'),('sclera after BACK','after_back_sclera'),('TIR','TIR_back')]
 for i,(t,k) in enumerate(legend):
  x=(i%4)*262+8;z=hh-49+(i//4)*20;dr.rectangle((x,z,x+13,z+13),fill=palette[k]);dr.text((x+20,z),t,fill='white')
 out.save(P/name)
board(['eye_pos72','eye_neg63','eyes_front','eyes_neg35','eyes_pos35'],'core-ID-witness.png')
board(['eye_pos67','eye_pos77','eye_neg58','eye_neg68'],'neighbor-ID-witness.png')
