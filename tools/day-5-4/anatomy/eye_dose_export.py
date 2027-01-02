"""Cold actual eye-dose geometry export for fixed first-hit diagnostic."""
import argparse,sys
from pathlib import Path
import bpy,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from export_native import F,mesh,select,attrs,sha
def main():
    p=argparse.ArgumentParser()
    for k in ('expected-sha','scene','prefix','key','out','reference-native'):p.add_argument('--'+k,required=True)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);assert sha(bpy.data.filepath)==a.expected_sha
    s=next(s for s in bpy.data.scenes if s.name.startswith(a.scene+' |'));select(s);o=s.objects[a.prefix+' | '+F];K=o.data.shape_keys.key_blocks;pk=next(k for k in K if 'Gentle purse' in k.name);k=K[a.key];assert k.value==0 and pk.value==0
    data={};ref=np.load(a.reference_native)
    for role in (F,'Ocular outer envelope R','Ocular outer envelope L','External pinna R','External pinna L','Bust underside closure'):
        ob=s.objects[a.prefix+' | '+role];v=mesh(ob);data.update({role+'__'+n:q for n,q in zip(('P','T','M','N'),v)})
        if role.startswith('Ocular'):
            for n,q in attrs(ob.data).items():
                if n.startswith('D41_'):assert np.array_equal(q,ref[role+'__attr__'+n]);data[role+'__attr__'+n]=q
    for purse in (0.,1.):
        pk.value=purse
        for pad in (0.,.5,1.):
            k.value=pad;select(s);P,T,M,N=mesh(o);assert np.array_equal(T,data[F+'__T']) and np.array_equal(M,data[F+'__M']);data[F+f'__purse_{purse:g}_pad_{pad:g}__P']=P
    k.value=0.;pk.value=0.;select(s);assert np.array_equal(mesh(o)[0],data[F+'__P']);np.savez_compressed(a.out,**data);print('EYE_DOSE_EXPORT',sha(a.out),flush=True)
if __name__=='__main__':main()
