"""Load a private family map and bounded optical configuration into an isolated scene."""
import json
from pathlib import Path
import numpy as np
from hair_absorption_d52 import apply_hair_optics
def apply_absorption(scene,prefix,config_path,family_path):
    cfg=json.loads(Path(config_path).read_text())
    with np.load(family_path,allow_pickle=False) as data:
        family=data['labels'].copy()
    return apply_hair_optics(scene,prefix,config=cfg,family=family)
