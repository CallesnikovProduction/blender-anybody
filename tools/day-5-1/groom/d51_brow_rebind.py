"""Ordered parent-frame transport for the selected native upper orbital tissue."""
import bpy,numpy as np,sys,json
from itertools import product
from pathlib import Path
for parent in Path(__file__).resolve().parents:
 for q in (parent/'tools',parent/'repo'/'tools'):
  if (q/'day-4-5/groom/d45_frame_transport.py').is_file():
   for z in ('day-4-5/groom','day-4-9/groom','day-4-8/groom','day-4-4/groom','day-3-9/groom','day-3-4/groom','day-3-3/groom','day-3-2/groom'): sys.path.insert(0,str(q/z))
   break
 else: continue
 break
else: raise RuntimeError('audited native helpers unavailable')
from d45_frame_transport import plan_layer,mapped,sha
from d34_layered_hair import choose,ROLES,FACE,Carrier
from d39_brow_infill import _read
from d39_lash_transport import _probe
from d33_facial_groom import Surface
from d32_aperture_groom_probe import mesh,coverage
from d48_facial_flow import opacity_context,signed_clear
from d49_active_eye import native_inputs,active_context
from d44_style_static_guard import boxes,roots_and_swept
L=('Scalp','Brows','Lashes'); EYES=('Ocular outer envelope R','Ocular outer envelope L')
N='D36 | Neutral tissue continuity'; P='D36 | Gentle purse • static pose'
def _scene(i): return next(s for s in bpy.data.scenes if s.name.startswith(f'{i:02d} |'))
def _obj(s,p,n): return s.objects[p+' | '+n]
def _geo(s,p):
 choose(s); r=tuple(k for k in ROLES[:5] if p+' | '+k in s.objects)+EYES
 return {k:mesh(_obj(s,p,k)) for k in r}
def _same(a,b): return a.keys()==b.keys() and all(np.array_equal(a[k],b[k]) for k in a)
def _phy(q,r,F,S,E):
 f=_probe(q,r,F,S,E)
 return {'root_signed_mm':list(f['root_signed_mm']),'bad_roots':int(f['root_signed_mm'][1]>=0),'lost_exit':len(f['lost']),'axis':len(f['axis']),'capsule':len(f['cap']),'axis_examples':sorted(f['axis'])[:20],'capsule_examples':sorted(f['cap'])[:20],'min_skin_mm':f['min_skin_mm'],'min_eye_mm':f['min_eye_mm'],'distal_signed_fail':sum(not signed_clear(F,p) for p in q)}
def _ok(row): return not any(row[k] for k in ('bad_roots','lost_exit','axis','capsule')) and not row.get('distal_signed_fail',0)
def _carrier(s,p,g):
 choose(s);F=Surface([_obj(s,p,FACE)]);S=Carrier([_obj(s,p,k) for k in g if k not in EYES]);E=Carrier([_obj(s,p,k) for k in EYES]);X=Carrier([_obj(s,p,k) for k in g]);return F,S,E,X
def apply_brow_rebind(scene,prefix,config=None):
 c=dict(config or {});old=_scene(int(c.get('source_scene_index',36)));sp=c.get('source_prefix','D49');assert old!=scene
 choose(old);ks0=_obj(old,sp,FACE).data.shape_keys.key_blocks; choose(scene);ks=_obj(scene,prefix,FACE).data.shape_keys.key_blocks
 keyrelief=c['relief_key'];keys=(N,P,keyrelief);keep=tuple(ks[k].value for k in keys);oldkeep=tuple(ks0[k].value for k in keys);assert keep==oldkeep==(1.,0.,0.)
 base=_geo(old,sp);actual=_geo(scene,prefix);assert base.keys()==actual.keys(); assert all(np.array_equal(base[k][1],actual[k][1]) for k in base)
 assert all(np.array_equal(base[k][0],actual[k][0]) for k in base if k!=FACE)
 maps=mapped({FACE:base[FACE]},{FACE:actual[FACE]},{});oldg={};newg={};plan={};objects={}
 for k in L:
  a=_obj(old,sp,k+' • strand groom');o=_obj(scene,prefix,k+' • strand groom');objects[k]=o
  choose(old);b=_read(a);choose(scene);p=_read(o);assert all(np.array_equal(x,y) for x,y in zip(b[:3],p[:3])) and _same(b[3],p[3])
  assert a.matrix_world==o.matrix_world and [x.material for x in a.material_slots]==[x.material for x in o.material_slots] and [x.link for x in a.material_slots]==[x.link for x in o.material_slots]
  assert o.data.users==1 and len(o.users_scene)==1 and not o.parent and not o.modifiers and not o.animation_data and o.data.surface is None
  q,r,n,Atr,h=plan_layer(k,a,o,{FACE:base[FACE]},{FACE:actual[FACE]},maps,c);oldg[k]=b;newg[k]=(q,r,n,Atr);plan[k]=h
  if k!='Brows': assert h['changed_curves']==0 and np.array_equal(q,b[0]), ('unapproved groom host change',k,h)
  print('D51_FRAME_PLAN',k,h,flush=True)
 F,S,E,X=_carrier(scene,prefix,actual);bx,moved=boxes(base,actual);q={k:_phy(*newg[k][:2],F,S,E) for k in ('Brows','Lashes')};q['Scalp']=roots_and_swept('Scalp',*newg['Scalp'][:2],F,S,E,X,bx)
 print('D51_BROW_PHYSICAL',q,flush=True);result={'plan':plan,'physical':q,'changed_triangles':moved,'states':[],'opacity':[]}
 if not all(_ok(x) for x in q.values()): return result|{'decision':'HOLD','reason':'selected actual physical'}
 V,T=actual[FACE];host={k:np.unique(newg[k][3]['d33_attach_triangle'][:,0]) for k in L}
 try:
  for n,p,a1 in product((0.,.5,1.),repeat=3):
   for k,value in zip(keys,(n,p,a1)):ks[k].value=value
   here=_geo(scene,prefix);assert all(np.array_equal(here[k][1],actual[k][1]) for k in here)
   vv,tt=here[FACE];assert all(np.array_equal(vv[tt[i]],V[T[i]]) for i in host.values()),('pose changes target host',n,p,a1)
   bx,mm=boxes(actual,here);F,S,E,X=_carrier(scene,prefix,here)
   row={k:roots_and_swept(k,*newg[k][:2],F,S,E,X,bx) for k in L};print('D51_BROW_STATE',n,p,a1,row,flush=True);result['states'].append({'state':[n,p,a1],'changed':mm,'groom':row})
   if not all(_ok(z) for z in row.values()):return result|{'decision':'HOLD','reason':'inherited pose physical'}
 finally:
  for k,v in zip(keys,keep):ks[k].value=v
  choose(scene)
 grids=opacity_context(_scene(int(c.get('grid_scene_index',35))),c.get('grid_prefix','D48'))
 pre=active_context(native_inputs(old,sp),grids);post=active_context(native_inputs(scene,prefix),grids)
 for a,b in zip(pre,post):
  az,el,side,B,g,m0,d0=a;_,_,_,_,_,m1,d1=b;vis=m1>0;IP=m1>=2;pu=m1==3;rows={};uo=np.zeros_like(vis);un=np.zeros_like(vis)
  for k in L:
   _,o,_=coverage(oldg[k][:2],B,g,d1,d1,vis,vis);_,z,_=coverage(newg[k][:2],B,g,d1,d1,vis,vis);uo|=o;un|=z
   rows[k]={'added_ap':int((z&~o&vis).sum()),'added_ip':int((z&~o&IP).sum()),'pupil':int((z&pu).sum())}
  assert not np.any(un&pu);row={'view':[az,el,side],'first_hit_label_delta':int(np.count_nonzero(m0!=m1)),'layers':rows,'union_added_ap':int((un&~uo&vis).sum()),'union_added_ip':int((un&~uo&IP).sum())};result['opacity'].append(row);print('D51_BROW_OPAQUE',row,flush=True)
  if any(z['added_ap'] or z['added_ip'] or z['pupil'] for z in rows.values()):return result|{'decision':'HOLD','reason':'new groom occlusion'}
 choose(scene);o=objects['Brows'];q,r,n,Atr=newg['Brows'];o.data.attributes['position'].data.foreach_set('vector',q.reshape(-1,3).ravel());o.data.update_tag();p,R,Nn,B=_read(o);assert np.array_equal(p,q) and np.array_equal(R,r) and np.array_equal(Nn,n) and all(np.array_equal(B[k],Atr[k]) for k in Atr if k!='position')
 for k in ('Scalp','Lashes'):
  x=_read(objects[k]);b=oldg[k];assert all(np.array_equal(v,w) for v,w in zip(x[:3],b[:3])) and _same(x[3],b[3])
 return result|{'decision':'PASS','limits':'Static native rendered carrier only; actual model polyline/maximum-radius and conservative changed-triangle swept exclusion. H1 selected skin safe via published prior exact source full physical witness plus direct changed region. No dynamic orbital selector.'}
