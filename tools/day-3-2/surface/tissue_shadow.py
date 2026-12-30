"""Native approximate direct shadow of actual opaque Snell endpoints, for tissue
illumination diagnosis. 5 fixed interior key samples, not integrated radiance.
Native cornea shadow-transparent graph intentionally bypassed, no data mutation."""
import argparse,json,sys
from pathlib import Path
from collections import Counter,defaultdict
import bpy,numpy as np
sys.dont_write_bytecode=True
p=argparse.ArgumentParser()
p.add_argument('--tools',type=Path,required=True);p.add_argument('--maps',type=Path,required=True);p.add_argument('--preset',type=Path,required=True)
p.add_argument('--source-sha',required=True);p.add_argument('--scene-index',type=int,required=True);p.add_argument('--prefix',required=True);p.add_argument('--out',type=Path,required=True)
p.add_argument('--modes',nargs='+',default=['eyes_front','eyes_neg35','eyes_pos35'])
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);sys.path.insert(0,str(a.tools))
from ray_common import Mesh,camera,digest,nearest,shadow,light_samples
from exit_map import path
assert digest(bpy.data.filepath)==a.source_sha
summary=json.loads((a.maps/'summary.json').read_text());assert summary['source_sha']==a.source_sha and summary['preset_sha']==digest(a.preset)
preset=json.loads(a.preset.read_text());s=next(s for s in bpy.data.scenes if s.name.startswith(f'{a.scene_index:02} |'));bpy.context.window.scene=s;bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
opaque=[];shells=[]
for side in ('R','L'):
 for role,suffix in [('cornea','Corneal shell'),('iris','Iris diaphragm'),('sclera','Scleral volume'),('pupil','Pupil baffle')]:
  mesh=Mesh(s.objects[f'{a.prefix} | {suffix} {side}'],role,side,dg);(shells if role=='cornea' else opaque).append(mesh)
for name in ('FaceFit and folded lid margins','Cranial vault and cervical support'):opaque.append(Mesh(s.objects[f'{a.prefix} | {name}'],'skin','-',dg))
keys={k:light_samples(preset,k) for k in ('window_left','window_right')};names=summary['class_names'];out={}
for mode in a.modes:
 q=np.load(a.maps/f'{mode}.npz');maps=q['class_maps'];S=q['eye_side'];h,w=S.shape;m=preset['modes'][mode];cam,right,up,d=camera(preset,m);step=m['span']/w
 rows=defaultdict(lambda:defaultdict(Counter));clear=np.full((2,h,w),-1,dtype=np.int8)
 for y,x in np.argwhere(S>0):
  o=cam+float((x+.5-w/2)*step)*right+float((h/2-y-.5)*step)*up
  f=nearest(opaque+shells,o,d,True);assert f
  cls,term,_,_,_=path(f,d,opaque,True)
  assert names[maps[3,y,x]]==cls
  if term is None or term[1].role not in ('sclera','iris','pupil'):continue
  sid='R' if S[y,x]==1 else 'L'
  for k,(name,targets) in enumerate(keys.items()):
   samples=[shadow(term,t,opaque) for t in targets];n=sum(g[0]=='clear' for g in samples);clear[k,y,x]=n
   count=rows[sid+'/'+cls][name];count['sites']+=1;count['no_direct_window_samples']+=int(n==0);count['all_five_clear']+=int(n==5);count['n_clear_total']+=n;count['centre:'+samples[0][0]]+=1
 out[mode]=rows
 np.savez_compressed(a.out.parent/(mode+'-tissue-shadow.npz'),clear_count=clear)
a.out.write_text(json.dumps({'source_sha':a.source_sha,'preset_sha':summary['preset_sha'],'scope':__doc__,'rows':out},indent=2)+'\n'); assert digest(bpy.data.filepath)==a.source_sha
