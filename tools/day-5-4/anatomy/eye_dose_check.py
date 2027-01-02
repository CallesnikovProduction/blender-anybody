"""Fixed source-derived camera first-hit check on cold actual native pose
arrays. Opaque role and pigment classifiers do not represent shader radiance,
groom, transmission, or identity. Config and native arrays external."""
import json,argparse,sys,hashlib
from pathlib import Path
import numpy as np
F='FaceFit and folded lid margins'
def main():
    p=argparse.ArgumentParser()
    for k in ('native','roles','fixture','shell-module','report','masks'):p.add_argument('--'+k,required=True)
    a=p.parse_args();sys.path.insert(0,str(Path(a.shell_module).resolve()));import shell_occupancy as S
    raw=np.load(a.native);cfg=json.load(open(a.roles));fx=json.load(open(a.fixture));data={k:raw[k]for k in raw.files};rows=[];masks={};allpass=True
    for item in cfg['cameras']:
        if item['id'] not in ('front','neg35','pos35','neg63','pos72'):continue
        camera=S.camera_from_mode(fx,item['mode'])
        for purse in (0.,1.):
            old=None
            for dose in (0.,.5,1.):
                data[F+'__P']=raw[F+f'__purse_{purse:g}_pad_{dose:g}__P'];ev,b=S.evaluate(data,camera,cfg['roles'])
                if old is None:old={k:v.copy()for k,v in b.items()}
                mask=(old['eye']!=0)|(b['eye']!=0);delta=(old['eye']!=b['eye']);role=(old['role']!=b['role'])&mask;pig=(old['pigment']!=b['pigment'])
                common=(old['eye']!=0)&(old['eye']==b['eye']);dep=float(np.max(abs(old['depth'][common]-b['depth'][common]),initial=0.))
                q={'view':item['id'],'existing_purse':purse,'pad':dose,'changed_eye_labels':int(delta.sum()),'changed_physical_eye_role':int(role.sum()),'changed_pigment_labels':int(pig.sum()),'common_eye_depth_max_m':dep,'eyes':ev};q['pass']=not any((q['changed_eye_labels'],q['changed_physical_eye_role'],q['changed_pigment_labels'])) and dep<1e-8
                allpass&=q['pass'];rows.append(q)
                for k in ('eye','role','pigment'):masks[item['id']+f'__purse_{purse:g}_pad_{dose:g}__'+k]=b[k].reshape(camera['height'],camera['width'])
                print('DIRECT_EYE_DOSE',item['id'],purse,dose,q['pass'],q['changed_eye_labels'],q['changed_physical_eye_role'],q['changed_pigment_labels'],flush=True)
    report={'decision':'PASS' if allpass else 'HOLD','view_pose_count':len(rows),'native_sha':S.sha(a.native),'fixture_sha':S.sha(a.fixture),'roles_sha':S.sha(a.roles),'scope':'actual cold native selected mesh surface ray labels/depth; no groom/radiance/identity claim','views':rows};Path(a.report).write_text(json.dumps(report,indent=2));np.savez_compressed(a.masks,**masks)
if __name__=='__main__':main()
