"""Read-only verification of native CURVE-domain evaluated triangle attachments.
Explicitly static; no animation, new root placement, or source references.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import bpy,numpy as np

def digest(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def stat(a):return dict(zip(('min','p50','p95','max'),map(float,np.quantile(a,[0,.5,.95,1])))) if len(a) else {}
def evaluated(o):
 e=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=e.to_mesh();m.calc_loop_triangles();V=np.array([tuple(e.matrix_world@x.co)for x in m.vertices],dtype='<f8');T=np.array([tuple(t.vertices)for t in m.loop_triangles],dtype='<i4');e.to_mesh_clear();return V,T

def verify(scene,prefix):
 bpy.context.window.scene=scene
 if 'Daylight | dressed study' in scene.view_layers:bpy.context.window.view_layer=scene.view_layers['Daylight | dressed study']
 bpy.context.view_layer.update();get=lambda n:scene.objects[prefix+' | '+n];carrier=[evaluated(get(n))for n in ('FaceFit and folded lid margins','Cranial vault and cervical support')];out={}
 for label in ('Scalp','Lashes','Brows'):
  o=get(label+' • strand groom');d=o.data
  if not d.attributes.get('d33_attach_triangle'):out[label]={'status':'N/A_NO_NEW_ATTACH_ATTRIBUTES'};continue
  c=np.array([len(x.points)for x in d.curves],dtype='<i4');starts=np.r_[0,np.cumsum(c)[:-1]];P=np.empty((len(d.points),3),dtype='<f4');d.attributes['position'].data.foreach_get('vector',P.ravel());roots=P[starts].astype(float);N=len(c)
  idx=np.empty(N,dtype='<i4');w=np.empty((N,3),dtype='<f4');inset=np.empty(N,dtype='<f4');d.attributes['d33_attach_triangle'].data.foreach_get('value',idx);d.attributes['d33_attach_bary'].data.foreach_get('vector',w.ravel());d.attributes['d33_attach_inset'].data.foreach_get('value',inset);own=np.zeros(N,dtype='<i4');
  if d.attributes.get('d33_attach_owner'):d.attributes['d33_attach_owner'].data.foreach_get('value',own)
  assert all(0<=x<2 for x in own);expect=np.empty_like(roots);local=None
  if d.attributes.get('d33_attach_local_offset'):
   local=np.empty((N,3),dtype='<f4');d.attributes['d33_attach_local_offset'].data.foreach_get('vector',local.ravel())
  for n in (0,1):
   j=np.flatnonzero(own==n);V,T=carrier[n];assert np.all((idx[j]>=0)&(idx[j]<len(T)));tri=V[T[idx[j]]];q=np.sum(tri*w[j,:,None],axis=1);normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normal/=np.linalg.norm(normal,axis=1)[:,None]
   if label!='Scalp':normal[normal[:,1]>0]*=-1
   if local is None:expect[j]=q-normal*inset[j,None]
   else:
    u=tri[:,1]-tri[:,0];u/=np.linalg.norm(u,axis=1)[:,None];v=np.cross(normal,u);expect[j]=q+u*local[j,0,None]+v*local[j,1,None]+normal*local[j,2,None]
  err=np.linalg.norm(expect-roots,axis=1)*1000;out[label]={'status':'PASS'if max(err)<.010 else 'HOLD','count':N,'root_replay_error_mm':stat(err),'errors_gt_0_01mm':int(np.count_nonzero(err>.010)),'bary_sum_error':float(np.max(np.abs(w.sum(1)-1))), 'bary_minmax':[float(w.min()),float(w.max())],'inset_mm':stat(inset*1000),'owner_counts':{str(k):int(np.count_nonzero(own==k))for k in (0,1)},'triangle_sha256':digest(idx),'bary_sha256':digest(w),'inset_sha256':digest(inset),'local_offset_sha256':digest(local) if local is not None else None}
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--scene-index',type=int,required=True);p.add_argument('--prefix',required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);h=hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest();assert h==a.expected_sha;s,=[s for s in bpy.data.scenes if s.name.startswith(f'{a.scene_index:02d} |')];r={'source_sha256':h,'layers':verify(s,a.prefix)};a.out.write_text(json.dumps(r,ensure_ascii=False,indent=2));print('ATTACHMENT_VERIFY',[(k,v['status'])for k,v in r['layers'].items()],flush=True)
