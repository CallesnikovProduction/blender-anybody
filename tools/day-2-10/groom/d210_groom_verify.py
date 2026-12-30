"""Independent native scene verification; no writes to scene or source. Model-only.
Use verify_groom(scene, prefix) for current final carrier. CLI optional below.
"""
from __future__ import annotations
import hashlib,json,sys
from pathlib import Path
import numpy as np
import bpy
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parent))
from d210_restyle_groom_v2 import Carrier,read_native,sha,quant,strand_contacts,projected_eye_samples

def verify_groom(scene,prefix):
    bpy.context.window.scene=scene;bpy.context.view_layer.update();get=lambda x:scene.objects[prefix+' | '+x]
    skin=Carrier([get('FaceFit and folded lid margins'),get('Cranial vault and cervical support')]);face=Carrier([get('FaceFit and folded lid margins')]); eyes=Carrier([get(n+' '+s)for n in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle')for s in 'RL'])
    all_obs=Carrier([get(n)for n in ('FaceFit and folded lid margins','Cranial vault and cervical support','External pinna R','External pinna L','Bust underside closure')]+[get(n+' '+s)for n in ('Scleral volume','Corneal shell','Iris diaphragm','Pupil baffle')for s in 'RL'])
    results={'carrier_mesh_hashes':all_obs.marks,'layers':{}}
    for label in ('Scalp','Lashes','Brows'):
        o=get(label+' • strand groom');
        if label=='Scalp':P,R,c=read_native(o)
        else:
            d=o.data;c=np.array([len(p.points)for p in d.curves],dtype='<i4');assert len(c) and np.all(c==c[0]);V=np.empty((len(d.points),3),dtype='<f4');rr=np.empty(len(V),dtype='<f4');d.attributes['position'].data.foreach_get('vector',V.ravel());d.attributes['radius'].data.foreach_get('value',rr);P=V.reshape(-1,int(c[0]),3);R=rr.reshape(-1,int(c[0]))
        root_rec=skin if label=='Scalp' else face;collider=all_obs if label=='Scalp' else face
        signed=[];bad_axis=[];bad_margin=[];no_first=[];eye_margin=[];eye_axis=[]
        for i,(strand,radius)in enumerate(zip(P,R)):
            signed.append(root_rec.root(strand[0])[0]);a,m=strand_contacts(strand,radius,collider)
            if a:bad_axis.append([i,a])
            if m:bad_margin.append([i,m])
            if label=='Scalp':
                if not skin.hit(strand[0],strand[1]):no_first.append(i)
            else:
                # Unlike intentional skin root exit, no contact with optics is wanted.
                for j,(A,B)in enumerate(zip(strand,strand[1:])):
                    if eyes.hit(A,B):eye_axis.append([i,j])
                    if eyes.under(A,B,max(radius[j:j+2])):eye_margin.append([i,j])
        rec={'positions_sha256':sha(P),'root_sha256':sha(P[:,0]),'first_exit_sha256':sha(P[:,:2]),'radius_sha256':sha(R),'counts_sha256':sha(c),'curves':len(P),'points':int(P.size//3),'all_root_signed_mm':quant(np.array(signed)*1000),'floating_roots_gt_0_10mm':sum(v>.0001 for v in signed),'missing_first_exit':len(no_first),'axis_contacts':len(bad_axis),'under_radius_contacts':len(bad_margin),'axis_examples':bad_axis[:10],'under_radius_examples':bad_margin[:10],'optic_axis_contacts':len(eye_axis),'optic_sample_margin_contacts':len(eye_margin),'material_names':[x.name for x in o.data.materials if x]}
        if label=='Scalp':rec['projected_hair_only_iris_vertices']=projected_eye_samples(P,R,scene,prefix)
        results['layers'][label]=rec
    fields=('floating_roots_gt_0_10mm','missing_first_exit','axis_contacts','under_radius_contacts','optic_axis_contacts','optic_sample_margin_contacts')
    strict=lambda d: 'STATIC_PASS' if not any(d[k]for k in fields) else 'HOLD'
    results['scalp_decision']=strict(results['layers']['Scalp'])
    results['facial_strict_decisions']={k:strict(results['layers'][k])for k in ('Lashes','Brows')}
    results['decision']='STATIC_PASS' if all(strict(d)=='STATIC_PASS' for d in results['layers'].values()) else 'HOLD'
    return results

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene-index',type=int,required=True);p.add_argument('--prefix',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--expected-sha',required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);src=Path(bpy.data.filepath);h=hashlib.sha256(src.read_bytes()).hexdigest();assert h==a.expected_sha and a.out.resolve()!=src.resolve()
    scene,=[s for s in bpy.data.scenes if s.name.startswith(f'{a.scene_index:02d} |')];r=verify_groom(scene,a.prefix);r['source_sha256']=h;a.out.write_text(json.dumps(r,ensure_ascii=False,indent=2));print('COLD_VERIFY',r['decision'],flush=True)
