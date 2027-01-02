"""Cold actual optional-key groom dependency. No edits/saves; restore key
values in finally. Inputs declare supported (nonstacked) states explicitly.
Baseline exact selected role certificate plus broad swept AABB or exact
capsule checks on changed real evaluated triangles. D33 unbound states held.
"""
import numpy as np,json
from pathlib import Path
from d54_brow_tier import get,array_sig,_read,choose,carriers,role_data,boxes,FACE
from d44_style_static_guard import ids as swept_ids
from d32_aperture_groom_probe import frame,coverage
from d49_active_eye import native_inputs,active_context
from d48_facial_flow import opacity_context

def check_optional(scene,prefix,config_data):
    c=json.loads(Path(config_data).read_text())if isinstance(config_data,(str,Path))else dict(config_data)
    choose(scene);g={k:_read(get(scene,prefix,k))for k in ('Scalp','Brows','Lashes')};K=scene.objects[prefix+' | '+FACE].data.shape_keys.key_blocks
    original={k.name:k.value for k in K if k.name!='Basis'};source=c['baseline_values'];extras=c['optional_states']
    assert original.keys()==(source.keys()|extras.keys()) and all(k in K for k in extras)
    assert source['D33 | Upper cranial volume • posterior balance']==1.
    states=c['states'];rows=[];op=[]
    def setvals(values):
        for n,v in values.items():K[n].value=float(v)
        choose(scene)
    def pose(st):
        setvals(source|{k:0. for k in extras}|st)
    try:
      for key,setting in extras.items():
       state_ids=setting['state_ids'];assert all(states[i].get('D33 | Upper cranial volume • posterior balance',1.)==1. for i in state_ids)
       for i in state_ids:
        pose(states[i]);base=role_data(scene,prefix);V,T=base[FACE]
        for dose in setting['doses']:
            K[key].value=float(dose);here=role_data(scene,prefix);w,t=here[FACE];assert np.array_equal(T,t);b,mm=boxes(base,here)
            C=carriers(scene,prefix);rep={}
            for layer,(P,R,N,A) in g.items():
                hosts=A['d33_attach_triangle'][:,0];same=np.array_equal(V[T[hosts]],w[t[hosts]]);J=swept_ids(P,R,b);bad=[];S= C[1];E=C[2];X=C[3]
                # Old intentional root embed only skin first segment, all
                # changed shaft candidates beyond first strictly physical.
                for k in J:
                    ii,j=divmod(int(k),P.shape[1]-1);a,z=P[ii,j:j+2];r=float(max(R[ii,j:j+2]));car=X if j else E
                    if car.hit(a,z)or not car.capsule(a,z,r):bad.append((ii,j))
                    if j==0:
                        if not C[0].axis(a,z):bad.append((ii,j))
                rep[layer]={'native_host_exact':bool(same),'swept_segments':int(len(J)),'bad_segments':bad[:20],'count':len(P)}
            row={'key':key,'old_state_id':i,'dose':dose,'moved':mm,'layers':rep}
            rows.append(row)
            if any(not x['native_host_exact']or x['bad_segments']for x in rep.values()):return {'decision':'HOLD','states':rows}
        K[key].value=0.
      # Actual eye first-hit visibility on selected independent max dose; no
      # old geometric changes assumed. Root/auditor owns full optics gate.
      historical=next(s for s in __import__('bpy').data.scenes if s.name.startswith('35 |'));gr=opacity_context(historical,'D48')
      for key,setting in extras.items():
        for i in setting.get('opacity_state_ids',[]):
            pose(states[i]);base=active_context(native_inputs(scene,prefix),gr)
            K[key].value=1.;target=active_context(native_inputs(scene,prefix),gr)
            for a,b in zip(base,target):
                az,el,side,B,grid,m,d=a;mm,dd=b[-2:];v=m>0;vv=mm>0
                cov0=np.zeros_like(v);cov1=np.zeros_like(v)
                for P,R,_,_ in g.values():
                    _,h,_=coverage((P,R),B,grid,d,d,v,v);_,z,_=coverage((P,R),B,grid,dd,dd,vv,vv);cov0|=h;cov1|=z
                # Same geometric cells common AP only; newly revealed pupil
                # may never be concealed, and report native label delta.
                add=cov1&~cov0;row={'key':key,'state':i,'view':[az,el,side],'new_common_ap_cover':int((add&v&vv).sum()),'new_common_ip_cover':int((add&(m>=2)&(mm>=2)).sum()),'pupil_cover':int((cov1&(mm==3)).sum()),'first_hit_delta':{str(x):int((mm==x).sum()-(m==x).sum()) for x in (1,2,3)}};op.append(row)
                if any(row[k]for k in ('new_common_ap_cover','new_common_ip_cover','pupil_cover')):return {'decision':'HOLD','states':rows,'opacity':op}
            K[key].value=0.
    finally:setvals(original)
    return {'decision':'PASS','states':rows,'opacity':op,'payload_hashes':{k:array_sig(v[3])for k,v in g.items()},'limit':'Only explicitly specified compatible static nonstacked states; inherited baseline certificates and ordered host exactness; no dynamics.'}
