"""Read-only exact native optimized static contact and root coverage verification.
CLI verifies actual frozen scene and prior archive root signature. No edits.
"""
from __future__ import annotations
import bpy,numpy as np,sys,json,argparse,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from d34_layered_hair import Carrier,ROLES,FACE,SUPPORT,HAIR,sha,stats,native,contacts,choose

def verify_hair(scene,prefix,old_scene,old_prefix):
 choose(old_scene);old,R0,N0=native(old_scene.objects[old_prefix+' | '+HAIR]);choose(scene);get=lambda k:scene.objects[prefix+' | '+k];P,R,N=native(get(HAIR));skin=Carrier([get(FACE),get(SUPPORT)]);ob=Carrier([get(n)for n in ROLES]);roots=[];lost=[];axis=[];bad=[];floats=[];bury=[]
 for i,p in enumerate(P):
  if i%5000==0:print('D34_COLD_HAIR',i,flush=True)
  s,d,_,_,_=skin.sign(p[0]);roots.append(s*1000)
  if s>.00010:floats.append(i)
  if s<-.001:bury.append(i)
  if not skin.hit(p[0],p[1]):lost.append(i)
  a,m=contacts(p,R[i],ob)
  if a:axis.append([i,a])
  if m:bad.append([i,m])
 face=Carrier([get(FACE)]);support=Carrier([get(SUPPORT)]);xc=(face.lo[0]+face.hi[0])*.5;yc=(face.lo[1]+support.hi[1])*.5;root=P[:,0];h=(root[:,2]-root[:,2].min())/np.ptp(root[:,2]);ang=np.arctan2(root[:,0]-xc,-(root[:,1]-yc));bins=np.linspace(-np.pi,np.pi,13);sectors={}
 for i in range(12):
  idx=(ang>=bins[i])&(ang<bins[i+1]);sectors[str(i)]={'all':int(idx.sum()),'upper':int((idx&(h>.75)).sum()),'mid':int((idx&(h>.35)&(h<=.75)).sum()),'lower':int((idx&(h<=.35)).sum())}
 attrs={};o=get(HAIR);old_o=old_scene.objects[old_prefix+' | '+HAIR];
 for name in ('d33_attach_owner','d33_attach_triangle','d33_attach_bary','d33_attach_inset','d33_attach_local_offset'):
  a=o.data.attributes[name];b=old_o.data.attributes[name];typ=a.data_type;dim=3 if typ=='FLOAT_VECTOR'else 1;dtype='<i4'if typ=='INT'else '<f4';A=np.empty(len(a.data)*dim,dtype=dtype);B=np.empty(len(b.data)*dim,dtype=dtype);a.data.foreach_get('vector'if dim==3 else 'value',A);b.data.foreach_get('vector'if dim==3 else 'value',B);attrs[name]={'sha256':sha(A),'prior_exact':bool(np.array_equal(A,B))}
 return {'decision':'PASS'if not(floats or bury or lost or axis or bad)else 'HOLD','positions_sha256':sha(P),'root_sha256':sha(P[:,0]),'native_first_exit_sha256':sha(P[:,:2]),'radii_sha256':sha(R),'root_and_exit_prior_exact':bool(np.array_equal(P[:,:2],old[:,:2])),'radii_prior_exact':bool(np.array_equal(R,R0)),'counts_prior_exact':bool(np.array_equal(N,N0)),'attributes':attrs,'carrier_mesh_hashes':ob.marks,'root_signed_mm':stats(roots),'floating_count':len(floats),'bury_count':len(bury),'missing_first_exit_count':len(lost),'distal_axis_count':sum(len(v[1])for v in axis),'distal_radius_or_uncertain_count':sum(len(v[1])for v in bad),'axis_examples':axis[:20],'radius_examples':bad[:20],'root_coverage_sector_counts':sectors,'root_coverage_limit':'Actual root population (360°×height sectors), not optical hair cap/skin visibility. Render top/rear/side for visible coverage. Exact first 2 controls and radius compared to prior archive. Conservative max-radius adaptive distance-Lipschitz test on actual static piecewise segments and axis; not arbitrary spline interpolation or moving fibers.'}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--scene-index',type=int,required=True);p.add_argument('--prefix',required=True);p.add_argument('--source-scene-index',type=int,default=19);p.add_argument('--source-prefix',default='D33');p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);h=hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest();assert h==a.expected_sha
 s,=[s for s in bpy.data.scenes if s.name.startswith(f'{a.scene_index:02d} |')];old,=[s for s in bpy.data.scenes if s.name.startswith(f'{a.source_scene_index:02d} |')];r=verify_hair(s,a.prefix,old,a.source_prefix);r['source_sha256']=h;a.out.write_text(json.dumps(r,indent=2));print('D34_COLD_HAIR',r['decision'],flush=True)
