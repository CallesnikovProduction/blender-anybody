"""Model-only board from exact paired native render sidecars. No retouch/resampling."""
import hashlib,json,sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
P=Path(sys.argv[1])
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
def make(take,dirs,labels,out,title):
    files=[P/d/(take+'.png') for d in dirs]
    ids=[json.loads(f.with_name(f.stem+'.camera.json').read_text())['fingerprint_sha256'] for f in files]
    assert len(set(ids))==1
    imgs=[Image.open(f).convert('RGB') for f in files];w,h=imgs[0].size;assert all(i.size==(w,h) for i in imgs)
    rows=(len(imgs)+1)//2;board=Image.new('RGB',(2*w+30,rows*(h+42)+72),(245,242,237));d=ImageDraw.Draw(board)
    d.text((12,10),title,font=font,fill=(20,20,20))
    for k,i in enumerate(imgs):
        x=10+(k%2)*(w+10);y=68+(k//2)*(h+42)
        d.text((x,y-25),labels[k],font=small,fill=(20,20,20));board.paste(i,(x,y))
    d.text((12,board.height-28),'Actual native model RGB • fixed camera/key • no denoise, retouch or color adjustment',font=small,fill=(30,30,30))
    board.save(P/out)
    return dict(png_sha=hashlib.sha256((P/out).read_bytes()).hexdigest(),native_fingerprint=ids[0],source_png_sha=[hashlib.sha256(f.read_bytes()).hexdigest() for f in files])
j={}
j['front']=make('S02_skin_front_window',['renders-I','renders-M1','renders-M2-base','renders-M2'],['H baseline | old skin','M1 | first appearance, retained comparison','M2 | natural base off','M2 | optional soft rose makeup'],'D33-surface-four-way-front.png','D33 | isolated surface development')
j['opposite']=make('S04_skin_neg35_opposite',['renders-M1','renders-M2'],['M1 | hard opposed key','M2 | hard opposed key'],'D33-surface-opposed-pair.png','D33 | material A/B under same opposed rake')
(P/'surface-board-manifest.json').write_text(json.dumps(j,indent=2)+'\n')
