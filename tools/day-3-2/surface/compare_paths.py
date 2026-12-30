"""Same exact pose raster, sample-aligned comparison of two optical path maps.
No image resemblance metric. A separate RGB comparison is mandatory.
"""
import argparse,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
p=argparse.ArgumentParser();p.add_argument('baseline',type=Path);p.add_argument('candidate',type=Path);p.add_argument('output',type=Path)
a=p.parse_args()
J=[json.loads((p/'summary.json').read_text()) for p in (a.baseline,a.candidate)]
assert J[0]['preset_sha']==J[1]['preset_sha'] and J[0]['step']==J[1]['step'] and J[0]['class_names']==J[1]['class_names'] and J[0]['mode_names']==J[1]['mode_names']
N=J[0]['class_names'];iris=('before_back_iris','after_back_iris','iris');pupil=('before_back_pupil','after_back_pupil','pupil')
def idx(*names):return [N.index(x) for x in names]
def is_(g,names):return np.isin(g,idx(*names))
def desc(A,S):
    sampled=A[0]!=N.index('unsampled');a3=A[3]
    def s(g):
        y,x=np.where(g)
        return {'n':len(y),'center_xy':np.array([x.mean(),y.mean()]).round(4).tolist() if len(y) else None,'span_xy':[(int(x.max())-int(x.min())),(int(y.max())-int(y.min()))] if len(y) else None}
    d={'first':Counter(N[c] for c in A[0][sampled]),'bypass':Counter(N[c] for c in A[1][sampled]),'straight':Counter(N[c] for c in A[2][sampled]),'native':Counter(N[c] for c in a3[sampled]),'by_side':{}}
    for side,z in [('R',1),('L',2)]:
        g=(S==z)&sampled
        if not g.any():continue
        Q={k:s(g&is_(a3,v)) for k,v in [('iris',iris),('pupil',pupil),('sclera',('sclera','before_back_sclera','after_back_sclera'))]}
        if Q['iris']['center_xy'] and Q['pupil']['center_xy']:
            I,Qp=Q['iris'],Q['pupil'];Q['projected_pupil_minus_iris_centres_xy']=(np.array(Qp['center_xy'])-np.array(I['center_xy'])).round(4).tolist()
        d['by_side'][side]=Q
    return d
out={'scope':__doc__,'baseline_source':J[0]['source_sha'],'candidate_source':J[1]['source_sha'],'preset_sha':J[0]['preset_sha'],'step':J[0]['step'],'views':{}}
for mode in J[0]['mode_names']:
    P,Q=[np.load(p/(mode+'.npz')) for p in (a.baseline,a.candidate)]
    A,B=P['class_maps'],Q['class_maps'];SA,SB=P['eye_side'],Q['eye_side'];assert A.shape==B.shape
    assert np.array_equal(A[0]==N.index('unsampled'),B[0]==N.index('unsampled'))
    pair={};first={};both=(A[0]!=N.index('unsampled'))&(B[0]!=N.index('unsampled'))
    for i,j in zip(A[3][both],B[3][both]):pair.setdefault(N[i],Counter())[N[j]]+=1
    for i,j in zip(A[0][both],B[0][both]):first.setdefault(N[i],Counter())[N[j]]+=1
    old_eye=both&is_(A[0],('sclera','outer_cornea','iris','pupil','iris_root'))
    new_eye=both&is_(B[0],('sclera','outer_cornea','iris','pupil','iris_root'))
    new_direct_sclera=A[0]==N.index('sclera')
    out['views'][mode]={
      'baseline':desc(A,SA),'candidate':desc(B,SB),'native_endpoint_transition':pair,'camera_first_hit_transition':first,
      'opaque_eye_open_first_area':{'baseline':int(old_eye.sum()),'candidate':int(new_eye.sum()),'lost':int((old_eye&~new_eye).sum()),'newly_visible':int((new_eye&~old_eye).sum())},
      'new_direct_exposed_iris_or_pupil':int(is_(B[0],('iris','pupil','iris_root')).sum()),
      'old_direct_sclera_to_new_iris_or_pupil':int((new_direct_sclera&is_(B[3],iris+pupil)).sum()),
      'old_deep_sclera_to_new_iris_or_pupil':int((is_(A[3],('after_back_sclera',))&is_(B[3],iris+pupil)).sum()),
      'old_deep_sclera_to_new_direct_sclera':int((is_(A[3],('after_back_sclera',))&is_(B[3],('sclera',))).sum()),
      'candidate_only_new_pre_post_sclera':int((is_(B[3],('before_back_sclera','after_back_sclera'))&~is_(A[3],('before_back_sclera','after_back_sclera'))).sum())
    }
a.output.write_text(json.dumps(out,indent=2)+'\n')
