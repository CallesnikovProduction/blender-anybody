"""Restore a private frozen synthetic native groom array with the reviewed generic material builder.
Environment variable D29_FROZEN_GROOM refers to a separately supplied, private NPZ.
No reference image or extracted human landmarks are accepted. Both history and carrier remain unchanged.
"""
import os,numpy as np
from pathlib import Path
import sys
try:
    from d29_native_groom_facial_detail import hair_material,make_curves
except ModuleNotFoundError:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent / "groom"))
    from d29_native_groom_facial_detail import hair_material,make_curves

def restore_frozen_groom(scene,prefix='D29'):
    f=os.environ['D29_FROZEN_GROOM']; data=np.load(f,allow_pickle=False)
    result={}
    for role,kind,mat_label in [('Lashes','lash','Neutral lash fibers'),('Brows','brow','Neutral brow fibers'),('Scalp','scalp','Neutral dimensional strands')]:
        if role+'_positions' not in data:continue
        pos=data[role+'_positions'];rad=data[role+'_radii'];lens=data[role+'_lengths']
        assert np.isfinite(pos).all() and np.isfinite(rad).all() and (rad>0).all() and (lens>=2).all() and lens.sum()==len(rad)==len(pos)
        ends=np.cumsum(lens)[:-1]
        paths=np.split(pos,ends);radii=np.split(rad,ends)
        label=prefix+' | '+role
        c,o,qa=make_curves(scene,label+' • strand groom',label+' • native groom',paths,radii,hair_material(prefix+' | '+mat_label,kind,detail=(role=='Lashes' and len(lens)>200)))
        result[role]=qa
    return result
