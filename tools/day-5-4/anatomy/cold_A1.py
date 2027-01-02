"""Cold native readback of the selected static A1 anatomy and zero control."""
import sys,argparse,json,hashlib
from pathlib import Path
import bpy,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from export_native import F,mesh,select,attrs,sha
def main():
    q=argparse.ArgumentParser()
    for k in ('expected-sha','native','field','states','key','out','report','scene','prefix'):q.add_argument('--'+k,required=True)
    a=q.parse_args(sys.argv[sys.argv.index('--')+1:]);assert sha(bpy.data.filepath)==a.expected_sha
    old=np.load(a.native);D=np.load(a.field)['delta'];s=next(x for x in bpy.data.scenes if x.name.startswith(a.scene+' |'));select(s);o=s.objects[a.prefix+' | '+F];K=o.data.shape_keys.key_blocks;assert K[a.key].value==0.
    save={k.name:float(k.value)for k in K if k.name not in ('Basis',a.key)};assert list(K.keys())[:-1]==old[F+'__key_names'].tolist()
    coords=np.array([np.array([tuple(v.co)for v in K[n].data])for n in old[F+'__key_names']]);assert np.array_equal(coords,old[F+'__keys']);assert np.array_equal(np.array([tuple(v.co)for v in o.data.vertices]),old[F+'__raw'])
    st=json.load(open(a.states))['states'];data={};errors=[]
    for i,z in enumerate(st):
        for n,v in save.items():K[n].value=z.get(n,v)
        K[a.key].value=0.;select(s);P,T,M,N=mesh(o);assert np.array_equal(P,old[F+'__state_'+str(i)+'__P'])
        K[a.key].value=1.;select(s);Q,U,V,_=mesh(o);assert np.array_equal(T,U) and np.array_equal(M,V);e=float(np.linalg.norm(Q-P-D,axis=1).max());assert e<1e-8;errors.append(e);data[F+'__state_'+str(i)+'__P']=Q
    for n,v in save.items():K[n].value=v
    K[a.key].value=0.;select(s);P,T,M,N=mesh(o);assert all(np.array_equal(x,old[F+'__'+k])for k,x in zip(('P','T','M','N'),(P,T,M,N)))
    K[a.key].value=1.;select(s)
    for role in (F,'Ocular outer envelope R','Ocular outer envelope L'):
        ob=s.objects[a.prefix+' | '+role];data.update({role+'__'+k:v for k,v in zip(('P','T','M','N'),mesh(ob))})
        if role!=F:
            assert all(np.array_equal(data[role+'__'+k],old[role+'__'+k])for k in ('P','T','M'))
            data.update({role+'__attr__'+n:v for n,v in attrs(ob.data).items() if n.startswith('D41_')})
    K[a.key].value=0.;select(s);assert np.array_equal(mesh(o)[0],P)
    np.savez_compressed(a.out,**data);r={'decision':'PASS','candidate_sha':a.expected_sha,'actual_selected_states':len(errors),'cold_pose_replay_max_nm':max(errors)*1e9,'neutral_P_T_M_N_exact':True,'old_raw_key_arrays_exact':True,'active_eye_shell_P_T_M_exact':True,'selected_export_sha':sha(a.out)};Path(a.report).write_text(json.dumps(r,indent=2));print('COLD_A1',r,flush=True)
if __name__=='__main__':main()
