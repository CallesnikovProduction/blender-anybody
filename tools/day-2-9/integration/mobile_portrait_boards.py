"""Build clean phone-width model-only comparison boards from explicitly provided PNGs.
All rows require matching control presets; no source media or reference overlays.
The JSON specification is a local manifest of rendered synthetic images, not personal observations.
"""
import argparse,json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser(description=__doc__);p.add_argument('spec',type=Path);p.add_argument('out',type=Path)
a=p.parse_args();spec=json.loads(a.spec.read_text());a.out.mkdir(exist_ok=True,parents=True)
fontpath=Path('/usr/share/fonts/truetype/dejavu');titlefont=ImageFont.truetype(str(fontpath/'DejaVuSans-Bold.ttf'),40);label=ImageFont.truetype(str(fontpath/'DejaVuSans.ttf'),29);subtitle=ImageFont.truetype(str(fontpath/'DejaVuSans.ttf'),27)
W=1080;g=18;C=(W-3*g)//2
for board in spec['boards']:
 name=board['name'];title=board['title'];rows=board['rows'];notes=board.get('notes',[])
 sizes=[]
 for q in rows:
  pair=[Image.open(Path(path)).convert('RGB') for path in q['images']]
  assert len(pair)==2
  if q.get('require_sidecars',True):
   paths=[Path(path).with_suffix('.camera.json') for path in q['images']]
   assert paths[0].read_bytes()==paths[1].read_bytes(),str(paths)
  # An explicit common pixel crop is allowed only to remove a known black render-border
  # margin in a diagnostic; never one crop per image or a perspective change.
  if q.get('shared_border_crop',False):
   assert pair[0].size==pair[1].size
   box=[x.convert('L').point(lambda v: 255 if v>8 else 0).getbbox() for x in pair];assert all(box)
   qbox=(max(0,min(x[0] for x in box)-4),max(0,min(x[1] for x in box)-4),min(pair[0].width,max(x[2] for x in box)+4),min(pair[0].height,max(x[3] for x in box)+4))
   pair=[x.crop(qbox) for x in pair]
  # Keep the original aspect/scale of both images and rescale equally.
  maxwidth=max(x.width for x in pair);maxheight=max(x.height for x in pair)
  ratio=min(C/maxwidth,700/maxheight)
  ims=[x.resize((round(x.width*ratio),round(x.height*ratio)),Image.Resampling.LANCZOS) for x in pair]
  sizes.append((q,ims,max(x.height for x in ims)))
 H=110+sum(i[2]+78 for i in sizes)+len(notes)*45+32
 im=Image.new('RGB',(W,H),'#202020');d=ImageDraw.Draw(im)
 if d.textlength(title,font=titlefont)>W-36:raise ValueError('Title too wide')
 d.text((g,21),title,font=titlefont,fill='#f4f1eb')
 y=94
 for q,pair,h in sizes:
  labs=q['labels'];assert len(labs)==2
  for x,img,l in zip((g,g+C+g),pair,labs):
   if d.textlength(l,font=label)>C:raise ValueError(f'Caption too wide: {l}')
   d.text((x,y),l,font=label,fill='#f2e9dd')
   im.paste(img,(x+(C-img.width)//2,y+45+(h-img.height)//2))
  y+=h+78
 for n in notes:
  if d.textlength(n,font=subtitle)>W-36:raise ValueError(f'Note too wide: {n}')
  d.text((g,y),n,font=subtitle,fill='#cfc8be');y+=45
 f=a.out/name;assert not f.exists();im.save(f)
 print(name,hashlib.sha256(f.read_bytes()).hexdigest(),im.size)
