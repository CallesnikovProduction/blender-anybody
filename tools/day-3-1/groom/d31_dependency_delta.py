"""Current candidate dependency delta against in-file historical scene, synthetic native only.
No asset edit. Old indexed triangle surface displacement, exact root/shaft hashes,
actual signed seat and first-exit regression. Separate known lash radius margin cases.
"""
import bpy,sys,json,hashlib,argparse
from pathlib import Path
import numpy as np
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parent))
from d31_root_interface import Mesh,arrays,choose_layer,sha,quant

def snap(s,prefix):
 choose_layer(s);get=lambda n:s.objects[prefix+' | '+n];names=('FaceFit and folded lid margins','Cranial vault and cervical support','External pinna R','External pinna L');ms={n:Mesh(get(n))for n in names};curves={n:arrays(get(n+' • strand groom'))for n in ('Scalp','Lashes','Brows')};return ms,curves

def nearest(ms,p,choices):
 return min([(ms[n].nearest(p),n)for n in choices],key=lambda t:t[0][3])
def bary(p,tri):
 b=tri[1]-tri[0];c=tri[2]-tri[0];u,v=np.linalg.lstsq(np.array([b,c]).T,p-tri[0],rcond=None)[0];return np.array([1-u-v,u,v])
def norm(tri):
 n=np.cross(tri[1]-tri[0],tri[2]-tri[0]);l=np.linalg.norm(n);return n/max(l,1e-16)
def first(ms,a,b,choices):return any(ms[n].ray(a,b)[0] is not None for n in choices)
def compare(old,new,oldp,newp):
 om,oc=snap(old,oldp);nm,nc=snap(new,newp);result={'old_scene':old.name,'new_scene':new.name,'carrier':{},'layers':{}}
 for n,x in om.items():
  y=nm[n];top=x.topology==y.topology and len(x.V)==len(y.V);d=np.linalg.norm(y.V-x.V,axis=1)*1000 if top else np.array([])
  result['carrier'][n]={'old_sha':x.signature,'new_sha':y.signature,'same_indexed_topology':top,'moved_vertices_gt_0_01mm':int((d>.01).sum()),'vertex_displacement_mm':quant(d)}
 for name,(Q,R,C)in oc.items():
  P,S,D=nc[name];same=(len(Q)==len(P) and np.array_equal(C,D));assert same,'Curves count/topology altered; manual integration review required'
  choices=('FaceFit and folded lid margins','Cranial vault and cervical support') if name=='Scalp' else ('FaceFit and folded lid margins',);delta=[];old_s=[];new_s=[];lost=[];gained=[];ownerchange=0;float_inds=[];deep=[];first_old=[];first_new=[];old_mapped=[];new_nearest=[]
  for i,(A,B)in enumerate(zip(Q,P)):
   p=Vector(A[0]);q=Vector(B[0]);(x,n,idx,dist),o=nearest(om,p,choices);(y,nn,j,nd),oo=nearest(nm,q,choices);sg=(p-x).dot(n);ng=(q-y).dot(nn);old_s.append(sg*1000);new_s.append(ng*1000);ownerchange+=int(o!=oo);new_nearest.append(nd*1000)
   if result['carrier'][o]['same_indexed_topology']:
    ids=om[o].T[idx];tri=om[o].V[ids];newtri=nm[o].V[ids];w=bary(np.asarray(x),tri);dn=norm(newtri)
    if np.dot(norm(tri),np.asarray(n))<0:dn=-dn
    pred=w@newtri+dn*sg;delta.append(float(np.linalg.norm(pred-np.asarray(p))*1000));old_mapped.append(pred)
   e0=first(om,p,Vector(A[1]),choices);e1=first(nm,q,Vector(B[1]),choices);first_old.append(e0);first_new.append(e1)
   if e0 and not e1:lost.append(i)
   if not e0 and e1:gained.append(i)
   if ng>.0001:float_inds.append(i)
   if ng<(-.001 if name=='Scalp' else -.00030):deep.append(i)
  r={'same_counts':same,'same_positions':sha(Q)==sha(P),'same_radii':sha(R)==sha(S),'same_roots':sha(Q[:,0])==sha(P[:,0]),'same_first_two':sha(Q[:,:2])==sha(P[:,:2]),'old_signed_mm':quant(old_s),'new_signed_mm':quant(new_s),'owner_changes':ownerchange,'predicted_root_move_mm_from_old_indexed_surface':quant(delta),'predicted_root_moves_gt_0_01mm':sum(v>.01 for v in delta),'predicted_root_moves_gt_0_1mm':sum(v>.1 for v in delta),'predicted_root_moves_gt_0_5mm':sum(v>.5 for v in delta),'old_first_exits_missing':sum(not x for x in first_old),'new_first_exits_missing':sum(not x for x in first_new),'first_exit_lost_count':len(lost),'first_exit_gained_count':len(gained),'first_exit_lost_indices':lost[:20],'floating_gt_0_10mm_count':len(float_inds),'floating_indices':float_inds[:20],'buried_seat_count':len(deep),'buried_indices':deep[:20]}
  if name=='Lashes':
   m=[]
   for label,mesh,V,radii in [('old',om,Q,R),('new',nm,P,S)]:
    for i,j in ((133,1),(135,1)):
     if i>=len(V):continue
     a,b=map(Vector,V[i,j:j+2]);rad=max(radii[i,j:j+2]);values=[(t,mesh[choices[0]].tree.find_nearest(a.lerp(b,t))[3])for t in (0.,.25,.5,.75,1.)];t,d=min(values,key=lambda rr:rr[1]);m.append({'version':label,'curve':i,'segment':j,'fraction':t,'distance_mm':d*1000,'max_radius_mm':float(rad*1000),'deficit_mm':float((rad-d)*1000),'axis_hit':first(mesh,a,b,choices)})
   r['known_lash_margin_cases']=m
  result['layers'][name]=r
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--old-index',type=int,default=16);p.add_argument('--new-index',type=int,default=17);p.add_argument('--old-prefix',default='D210');p.add_argument('--new-prefix',default='D31');p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);h=hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest();assert h==a.expected_sha;get=lambda n:next(s for s in bpy.data.scenes if s.name.startswith(f'{n:02d} |'));r=compare(get(a.old_index),get(a.new_index),a.old_prefix,a.new_prefix);r['source_sha256']=h;a.out.write_text(json.dumps(r,ensure_ascii=False,indent=2));print('DEPENDENCY_DELTA_COMPLETE',flush=True)
