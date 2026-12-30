"""Coordinate the isolated anatomy/Surface interfaces; fail before saving on any gate."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
for role in ('anatomy','surface'):sys.path.insert(0,str(ROOT/role))
from cheek_geometry import apply_cheek
from surface_d38 import apply_tissue
def apply_components(scene,prefix,c,selected=1.):
    anatomy=apply_cheek(scene,prefix,c,selected=selected)
    surface=apply_tissue(scene,prefix=prefix,field_key=anatomy['key'],field_delta=anatomy['world_delta_m'])
    return {'anatomy':anatomy,'surface':surface}

def apply_components_B(scene,prefix,c,selected=1.):
    from cheek_b_geometry import apply_cheek as apply_screened_cheek
    anatomy=apply_screened_cheek(scene,prefix,c,selected=selected)
    surface=apply_tissue(scene,prefix=prefix,field_key=anatomy['key'],field_delta=anatomy['world_delta_m'])
    return {'anatomy':anatomy,'surface':surface}
