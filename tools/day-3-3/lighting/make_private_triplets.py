"""Private source/model comparison. Generic rigid crop+uniform scale only; model frame sidecars must be byte-identical across versions. No embedded source data."""
import argparse,json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageOps
p=argparse.ArgumentParser();p.add_argument('--envelope',type=Path,required=True);p.add_argument('--selections',type=Path,required=True);p.add_argument('--source-dir',type=Path,required=True);p.add_argument('--source-map',type=Path,required=True);p.add_argument('--before',type=Path,required=True);p.add_argument('--after',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--take',nargs='+',required=True);p.add_argument('--after-label',required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
env=json.loads(a.envelope.read_text());sel=json.loads(a.selections.read_text());source_map=json.loads(a.source_map.read_text());meta={};font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';big=ImageFont.truetype(font,24);med=ImageFont.truetype(font,18);small=ImageFont.truetype(font,14);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for row in sel:
 n=row['id'];
 if n not in a.take:continue
 b=a.before/(n+'.png');c=a.after/(n+'.png');bs=a.before/(n+'.camera.json');cs=a.after/(n+'.camera.json');assert bs.read_bytes()==cs.read_bytes(),f'Mismatched fixture {n}'
 B=Image.open(b);C=Image.open(c);B.load();C.load();B=B.convert('RGB');C=C.convert('RGB');assert B.size==C.size
 pan=env['panels'][row['panel']];x0,y0,x1,y1=pan['source_crop'];z=row['crop'];src=Image.open(a.source_dir/source_map[row['panel']]);pic=src.crop((x0+z[0],y0+z[1],x0+z[2],y0+z[3])).convert('RGB');pic=pic.resize(B.size,Image.Resampling.LANCZOS) if pic.size!=B.size else pic
 if row['mirror']:B=ImageOps.mirror(B);C=ImageOps.mirror(C)
 w,h=B.size; gap=12; pad=20; head=104; foot=84;board=Image.new('RGB',(3*w+2*pad+2*gap,h+head+foot),'#20242a');d=ImageDraw.Draw(board);d.text((pad,10),f'{row["panel"]} • '+{'clay':'Bare anatomy','native':'Native portrait / features'}[row['mode']],font=big,fill='#f7f7f7');d.text((pad,42),'Approximate perspective; original source light/expression retained. No local warp.',font=small,fill='#dce2e5')
 labels=['01  Original reference','02  Previous / I16','03  '+a.after_label]
 for k,(label,img) in enumerate(zip(labels,(pic,B,C))):
  x=pad+k*(w+gap);d.text((x,head-34),label,font=med,fill='white');board.paste(img,(x,head))
 mode='gray, no groom/cornea' if row['mode']=='clay' else 'native transparent cornea; editable groom and materials'
 d.text((pad,h+head+12),f'{w}×{h}px matched render pixels | {row["samples"]} max samples raw adaptive | {mode}',font=small,fill='#dce2e5')
 d.text((pad,h+head+34),f'Source crop: rigid {row["scale"]:.2f}×; '+('model views mirrored for this source only. ' if row['mirror'] else '')+'Camera not calibrated; hairstyle and expression differ.',font=small,fill='#dce2e5')
 d.text((pad,h+head+56),'These comparisons diagnose visible form, not a percent likeness or individual hidden-skull measurement.',font=small,fill='#dce2e5')
 dest=a.out/(n+'-triplet-private.png');board.save(dest,optimize=True)
 meta[n]={'original_file':source_map[row['panel']],'crop_source':[x0+z[0],y0+z[1],x0+z[2],y0+z[3]],'uniform_scale':row['scale'],'display_model_mirror':row['mirror'],'before_png_sha256':sha(b),'after_png_sha256':sha(c),'same_sidecar_sha256':sha(bs),'board_sha256':sha(dest),'size':board.size}
(a.out/'triplet-proof-private.json').write_text(json.dumps(meta,indent=2))
