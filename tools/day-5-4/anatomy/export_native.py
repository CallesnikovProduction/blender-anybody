"""Read-only actual native state probe for an isolated static pose study."""
import sys, argparse, itertools, json, hashlib
from pathlib import Path
import bpy, numpy as np
from mathutils.bvhtree import BVHTree
F='FaceFit and folded lid margins'

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def mesh(o):
    ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=ev.to_mesh()
    try:
        m.calc_loop_triangles();p=np.asarray([tuple(ev.matrix_world@v.co) for v in m.vertices]);t=np.asarray([tuple(x.vertices) for x in m.loop_triangles],np.int64);M=np.asarray([m.polygons[x.polygon_index].material_index for x in m.loop_triangles],np.int64);N=np.asarray([tuple(x.vector) for x in m.corner_normals]).reshape(-1,3,3)
        return p,t,M,N
    finally:ev.to_mesh_clear()
def tree(p,t):return BVHTree.FromPolygons(p.tolist(),t.tolist(),all_triangles=True)
def select(s):
    bpy.context.window.scene=s;bpy.context.window.view_layer=s.view_layers['Daylight | dressed study'];bpy.context.view_layer.update()
def attrs(d):
    out={}
    for a in d.attributes:
        k={'FLOAT':'value','FLOAT_VECTOR':'vector','FLOAT2':'vector','INT':'value','BOOLEAN':'value','FLOAT_COLOR':'color','BYTE_COLOR':'color'}.get(a.data_type)
        if k:
            # Native Curves position/radius use bulk RNA to avoid Python copies.
            if d.__class__.__name__=='Curves' and a.name in ('position','radius'):
                q=np.empty((len(a.data),3),np.float32) if a.name=='position' else np.empty(len(a.data),np.float32);a.data.foreach_get(k,q.ravel())
            else:q=np.asarray([getattr(v,k) if k=='value' else tuple(getattr(v,k)) for v in a.data])
            out[a.name]=q
    return out
def main():
    q=argparse.ArgumentParser()
    for k in ('expected-sha','scene','prefix','out','states'):q.add_argument('--'+k,required=True)
    a=q.parse_args(sys.argv[sys.argv.index('--')+1:]);assert sha(bpy.data.filepath)==a.expected_sha
    s=next(x for x in bpy.data.scenes if x.name.startswith(a.scene+' |'));select(s);o=s.objects[a.prefix+' | '+F];p,t,m,n=mesh(o);K=o.data.shape_keys.key_blocks
    save={k.name:float(k.value) for k in K if k.name!='Basis'};names=list(save);assert len(names)==5
    purse=next(k for k in names if 'Gentle purse' in k);neutral=next(k for k in names if 'Neutral tissue' in k);relief=next(k for k in names if 'Alar-cheek' in k);e24=next(k for k in names if 'Designed eyelid' in k);crown=next(k for k in names if 'cranial volume' in k)
    states=[{purse:p,neutral:n,relief:r} for p,n,r in itertools.product((0.,.5,1.),repeat=3)] + [{e24:v} for v in (0.,.5,1.)]+[{crown:v} for v in (0.,.5,1.)]
    data={};others={}
    for ob in s.objects:
        if not ob.name.startswith(a.prefix+' | '):continue
        name=ob.name.split(' | ',1)[1]
        if ob.type=='MESH':
            val=mesh(ob);data.update({name+'__'+k:v for k,v in zip(('P','T','M','N'),val)});data[name+'__matrix']=np.asarray(ob.matrix_world)
            if ob!=o:others[name]=tree(val[0],val[1])
        elif ob.type=='CURVES':
            assert not ob.modifiers and np.array_equal(np.asarray(ob.matrix_world),np.eye(4));data[name+'__counts']=np.array([len(x.points) for x in ob.data.curves]);data.update({name+'__attr__'+k:v for k,v in attrs(ob.data).items()})
    data[F+'__raw']=np.array([tuple(v.co) for v in o.data.vertices]);data[F+'__keys']=np.array([np.array([tuple(v.co) for v in k.data])for k in K]);data[F+'__key_names']=np.asarray([k.name for k in K]);data[F+'__key_values']=np.array([float(k.value) for k in K])
    for g in o.vertex_groups:
        w=np.zeros(len(p));idx=g.index
        for v in o.data.vertices:
            for a0 in v.groups:
                if a0.group==idx:w[v.index]=a0.weight
        data[F+'__group__'+g.name]=w
    data.update({F+'__attr__'+k:v for k,v in attrs(o.data).items()})
    cp=set()
    for i,st in enumerate(states):
        for k,v in save.items():K[k].value=st.get(k,v)
        select(s);P,T,M,_=mesh(o);assert np.array_equal(t,T) and np.array_equal(m,M)
        data[F+'__state_'+str(i)+'__P']=P
        X=tree(P,T)
        for name,Y in others.items():
            q=np.array(sorted(set(X.overlap(Y))),int).reshape(-1,2)
            data[F+'__state_'+str(i)+'__contact__'+name]=q;cp.update(q[:,0].tolist())
    for k,v in save.items():K[k].value=v
    select(s);assert np.array_equal(mesh(o)[0],p)
    data[F+'__external_contact_parents']=np.array(sorted(cp),int)
    np.savez_compressed(a.out,**data);Path(a.states).write_text(json.dumps({'states':states,'key_values':save},indent=2))
    print('NATIVE_EXPORT',len(p),len(t),len(states),len(cp),len(data),flush=True)
if __name__=='__main__':main()
