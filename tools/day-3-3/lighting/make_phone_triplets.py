"""Convert existing 3-column diagnostic board to native-pixel phone-friendly vertical order. No image edits/warp."""
import argparse
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser();p.add_argument('--board',type=Path,required=True);p.add_argument('--title',required=True);p.add_argument('--after-label',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();src=Image.open(a.board).convert('RGB');w=(src.width-64)//3;h=src.height-188
assert 3*w+64==src.width and h>0
pad=20;head=64;label_h=36;ft=96;W=w+2*pad;H=head+3*(h+label_h+10)+ft;out=Image.new('RGB',(W,H),'#20242a');d=ImageDraw.Draw(out);font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';big=ImageFont.truetype(font,21);med=ImageFont.truetype(font,18);small=ImageFont.truetype(font,13)
d.text((pad,10),a.title,font=big,fill='white');d.text((pad,36),'Same approximate camera • native pixel panels',font=small,fill='#dce2e5')
for i,t in enumerate(('01  Original reference','02  Previous / I16','03  '+a.after_label)):
 x=20+i*(w+12);pic=src.crop((x,104,x+w,104+h));y=head+i*(h+label_h+10);d.text((pad,y+4),t,font=med,fill='white');out.paste(pic,(pad,y+label_h))
y=head+3*(h+label_h+10);d.text((pad,y+4),'Original light/expression differ.',font=small,fill='#dce2e5');d.text((pad,y+25),'Model camera and light locked before comparison.',font=small,fill='#dce2e5');d.text((pad,y+46),'No local warp; registration approximate.',font=small,fill='#dce2e5');d.text((pad,y+67),'No measured identity or hidden skull claim.',font=small,fill='#dce2e5');out.save(a.out,optimize=True)
