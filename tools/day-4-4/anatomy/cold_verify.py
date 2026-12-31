"""Cold compare exact frozen base/candidate. No save or geometry authoring."""
import bpy,sys,json,hashlib,itertools,argparse
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent));from apply_craniofacial import _helpers,quality,sha
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--base-sha',required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--candidate-sha',required=True);p.add_argument('--cfg',type=Path,required=True);p.add_argument('--prefix',required=True);p.add_argument('--scene',required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--native',type=Path,required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);assert sha(a.base)==a.base_sha and sha(a.candidate)==a.candidate_sha and not a.report.exists() and not a.native.exists();c=json.loads(a.cfg.read_text());R=_helpers(c)
field=np.load(c['field_path']);D=field['delta'];lock=field['locked'];P0=np.load(c['native_path'])
def open_scene(path):
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False);s=bpy.data.scenes[a.scene];bpy.context.window.scene=s;bpy.context.window.view_layer=s.view_layers['Daylight | dressed study'];bpy.context.view_layer.update();o=s.objects[a.prefix+' | '+R.F];K=o.data.shape_keys.key_blocks;assert not o.data.has_custom_normals
    return s,o,K
def meta(o,K,exclude=()):
    return {'raw':np.asarray([tuple(v.co)for v in o.data.vertices]),'keycoords':{k.name:np.asarray([tuple(v.co)for v in k.data])for k in K if k.name not in exclude},'keymeta':{k.name:(k.slider_min,k.slider_max,k.interpolation,k.relative_key.name,k.vertex_group,k.mute,k.value)for k in K if k.name not in exclude},'attrs':{x.name:R.attrvals(x)[1]for x in o.data.attributes if not x.name.startswith('.')and x.name!='position'and x.data_type in ('FLOAT','FLOAT_VECTOR','BYTE_COLOR','FLOAT_COLOR','INT','BOOLEAN','FLOAT2')},'edges':np.asarray([tuple(e.vertices)for e in o.data.edges]),'loops':np.asarray([(l.vertex_index,l.edge_index)for l in o.data.loops]),'groups':[(g.name,g.lock_weight)for g in o.vertex_groups],'weights':[[(g.group,g.weight)for g in v.groups]for v in o.data.vertices],'slots':[(s.link,s.material.name if s.material else None)for s in o.material_slots],'fallback':[m.name for m in o.data.materials]}
def eq(A,B):
    assert type(A)==type(B)
    if isinstance(A,np.ndarray):assert np.array_equal(A,B)
    elif isinstance(A,dict):
        assert A.keys()==B.keys()
        for k in A:eq(A[k],B[k])
    elif isinstance(A,(list,tuple)):
        assert len(A)==len(B)
        for x,y in zip(A,B):eq(x,y)
    else:assert A==B
def others(s,o):
    return {ob.name:R.native(ob,True)for ob in s.objects if ob.type=='MESH'and ob!=o}
def snap(o,other):
    z=R.native(o,True);X=R.tree(z);return z,R.nonincident(X,z[1]),{n:set(X.overlap(t))for n,t in other.items()},R.witnesses({R.F:z},{R.F:X},c)
s,o,K=open_scene(a.base);m0=meta(o,K);other0=others(s,o);ot={n:R.tree(z) for n,z in other0.items()};saved={k.name:k.value for k in K if k.name!='Basis'}
states=[saved|dict(zip([c['N1'],c['purse']],v))for v in itertools.product((0.,.5,1.),repeat=2)]
for k in saved:
    if k not in (c['N1'],c['purse'],*c['inactive_keys']):states.extend(saved|{k:x}for x in (0.,.5,1.))
bas=[]
for st in states:
    for k,v in st.items():K[k].value=v
    bpy.context.view_layer.update();bas.append(snap(o,ot))
s,o,K=open_scene(a.candidate);assert K[c['new_key']].value==1.;eq(meta(o,K,(c['new_key'],)),m0);other1=others(s,o);eq(other1,other0);ot={n:R.tree(z)for n,z in other1.items()};E=R.edges(P0['T']);active_tri=np.linalg.norm(D,axis=1)[P0['T']].max(1)>1.e-12
native=R.native(o,True);assert np.array_equal(native[1],P0['T'])and np.array_equal(native[2],P0['M'])
np.savez_compressed(a.native,P=native[0],T=native[1],M=native[2],N=native[3],old_face_triangles=P0['old_face_triangles'],locked=lock,delta=native[0]-P0['P'])
out=[]
for st,(z0,ss0,cc0,w0) in zip(states,bas):
    for k,v in st.items():K[k].value=v
    for v in (1.,0.,.5,0.):
        K[c['new_key']].value=v;bpy.context.view_layer.update();z,ss,cc,w=snap(o,ot);assert np.array_equal(z[1],z0[1])and np.array_equal(z[2],z0[2])and ss==ss0 and cc==cc0
        R.witness_equal(w0,w,np.arange(len(z[1])),1.e-7)
        p0=z0[0];p=z[0];err=float(np.max(np.linalg.norm(p-p0-D*v,axis=1)));assert err<1.e-7 and np.array_equal(p[lock],p0[lock])
        q=quality(p0,z[1],p-p0,c,E,active_tri)
        if v==0:assert np.array_equal(p,p0)and np.array_equal(z[3],z0[3])
        out.append({'state':st,'value':v,'replay_error_m':err,**q})
rep={'cold_states':len(out),'max_replay_m':max(x['replay_error_m']for x in out),'min_area_ratio':min(x['min_area_ratio']for x in out),'max_area_ratio':max(x['max_area_ratio']for x in out),'min_dot':min(x['min_normal_dot']for x in out),'principal_min':min(x['principal_min']for x in out),'principal_max':max(x['principal_max']for x in out),'max_dihedral_growth_deg':max(x['max_dihedral_growth_deg']for x in out),'all_old_payloads_exact':True,'all_locked_exact':True,'all_external_self_pairs_exact':True,'all_witness_exact':True,'rollback_zero_coords_normals_exact':True,'states':out}
a.report.write_text(json.dumps(rep,indent=2)+'\n');print(json.dumps({k:v for k,v in rep.items()if k!='states'}));assert sha(a.base)==a.base_sha and sha(a.candidate)==a.candidate_sha
