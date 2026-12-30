"""Apply the native static groom to the explicitly named isolated scene.
No original data, no reference-derived coordinates or historical groom modifications.
"""
from pathlib import Path
import sys
try:
    from d29_native_groom_facial_detail import build_groom
except ModuleNotFoundError:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent / "groom"))
    from d29_native_groom_facial_detail import build_groom

def apply_groom(scene,prefix='D29'):
    required=(f'{prefix} | External pinna R',f'{prefix} | External pinna L')
    ears=tuple(n for n in required if n in scene.objects)
    if len(ears)!=2:raise ValueError('Expected the checked paired attachment before final groom.')
    return build_groom(scene,
                       f'{prefix} | FaceFit and folded lid margins',
                       f'{prefix} | Cranial vault and cervical support',
                       ear_names=ears,prefix=prefix,hair_count=18500,dense_lashes=True)
