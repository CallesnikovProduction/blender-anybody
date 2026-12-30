"""Two-column matched model-only sheets. No local warping or case-dependent crop.
Usage: python portrait_board.py --set 'Before' DIR --set 'After' DIR --preset JSON --takes IDS --out FILE --title TEXT
For a baseline single set, tiles go two across.
"""
import argparse,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
def getfont(size,bold=False):
 candidates=['/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if bold else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
 for a in candidates:
  try:return ImageFont.truetype(a,size)
  except OSError:pass
 return ImageFont.load_default()
def main():
 p=argparse.ArgumentParser();p.add_argument('--set',action='append',nargs=2,required=True);p.add_argument('--preset',type=Path,required=True);p.add_argument('--takes',nargs='+',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--title',required=True);a=p.parse_args()
 if len(a.set)>2:raise ValueError('Use two matched sets per phone board')
 spec=json.loads(a.preset.read_text()); take_table={x[0]:x for x in spec['takes']}
 width=1040; margin=24; gap=12; col=(width-2*margin-gap)//2
 images=[]
 for n in a.takes:
  for label,folder in a.set:
   render=Image.open(Path(folder)/(n+'.png')); render.load()
   w,h=render.size; scale=col/w; render=render.resize((col,int(round(h*scale))),Image.Resampling.LANCZOS) if w!=col else render
   _,pose,light,mode=take_table[n]
   images.append((render,label,n,f'{pose} • {light} • {mode}'))
 # One row always uses same take for comparisons. Boards for baseline use alternating take columns.
 rows=[images[i:i+2] for i in range(0,len(images),2)]; header=96; cap_h=66
 row_heights=[max(z[0].height for z in row)+cap_h+gap for row in rows]
 board=Image.new('RGB',(width,header+sum(row_heights)+margin),(20,23,26));draw=ImageDraw.Draw(board)
 draw.text((margin,20),a.title,fill=(250,250,250),font=getfont(30,True))
 draw.text((margin,60),'Native Blender • same exposure, cameras and frame rules • model-only',fill=(180,190,196),font=getfont(16))
 y=header
 for row,rh in zip(rows,row_heights):
  for i,(im,label,n,desc) in enumerate(row):
   x=margin+i*(col+gap)
   draw.text((x,y),f'{label} | {n[:2]}',fill=(241,241,241),font=getfont(20,True))
   draw.text((x,y+29),desc,fill=(188,190,190),font=getfont(13))
   board.paste(im,(x,y+cap_h))
  y+=rh
 a.out.parent.mkdir(parents=True,exist_ok=True);board.save(a.out,format='PNG',compress_level=7)
if __name__=='__main__':main()
