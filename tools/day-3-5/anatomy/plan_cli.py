"""Generate a private native replay plan from an explicit neutral model export and config."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from perioral_plan import plan
p=argparse.ArgumentParser()
p.add_argument('--native',type=Path,required=True)
p.add_argument('--config',type=Path,required=True)
p.add_argument('--out-plan',type=Path,required=True)
p.add_argument('--out-pilot',type=Path,required=True)
a=p.parse_args()
assert not a.out_plan.exists() and not a.out_pilot.exists()
x=np.load(a.native);cfg=json.loads(a.config.read_text())
V,Q,T,parents,R=plan(x['face'],x['tri'],x['mat'],cfg)
R['config']=cfg;h=hashlib.sha256();h.update(x['face'].astype('<f8').tobytes());h.update(x['tri'].astype('<i8').tobytes());h.update(x['mat'].astype('<i8').tobytes());R['native_fingerprint']=h.hexdigest()
a.out_plan.write_text(json.dumps(R,indent=2));np.savez_compressed(a.out_pilot,p0=V,p1=Q,tri=T,parent=parents)
