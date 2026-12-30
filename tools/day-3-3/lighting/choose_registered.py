"""Convert explicit frozen camera envelope into private perspective render presets. Generic input; no embedded source features."""
import argparse,json,copy
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--envelope',type=Path,required=True);p.add_argument('--recipe',type=Path,required=True);p.add_argument('--selections',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();env=json.loads(a.envelope.read_text());r=json.loads(a.recipe.read_text());sel=json.loads(a.selections.read_text());r['modes']={};r['takes']=[]
for row in sel:
 name=row['id'];panel=env['panels'][row['panel']];c=next(c for c in panel['cases'] if c['f']==row['f'] and c['mirror']==row['mirror'] and c['tag']=='mid' and c['c']==row['c']);f,cx,cy=c['f'],*c['c'];x0,y0,x1,y1=row['crop'];w0,h0=panel['size'];sc=row['scale'];w,h=round((x1-x0)*sc),round((y1-y0)*sc)
 if abs(w/(x1-x0)-sc)>1e-8 or abs(h/(y1-y0)-sc)>1e-8:raise ValueError('Crop must scale uniformly exactly')
 if row['mirror']:x0=w0-x1 # render once in unmirrored camera coordinates; reflect output on labelled board only
 cx=(cx-x0+.5)*sc-.5;cy=(cy-y0+.5)*sc-.5;f*=sc
 r['modes'][name]={'x':0,'az':0,'el':0,'span':.455,'size':[w,h],'projection':'PERSP','distance':.65,'samples':row['samples'],'sensor_mm':36,'lens_mm':36*f/w,'camera_matrix_world':c['camera_matrix_world']+[[0,0,0,1]],'intrinsics_px':[f,cx,cy]}
 r['takes'].append([name,name,row['light'],row['mode']])
a.out.write_text(json.dumps(r,indent=2))
