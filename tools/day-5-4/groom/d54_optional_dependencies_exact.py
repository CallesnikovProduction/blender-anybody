"""Cold actual optional-key groom dependency. No edits/saves; restore key
values in finally. Inputs declare supported (nonstacked) states explicitly.
Baseline exact selected role certificate plus broad swept AABB or exact
capsule checks on changed real evaluated triangles. D33 unbound states held.
"""
import numpy as np,json
from pathlib import Path
from d54_brow_tier import get,array_sig,_read,choose,carriers,role_data,boxes,FACE
from d44_style_static_guard import ids as swept_ids
from d32_aperture_groom_probe import frame,coverage,grid_for,mesh
from d49_active_eye import native_inputs,active_context
from d48_facial_flow import VIEWS

def fixed_grids():
    # Exactly the same historical role bounds/step as opacity_context;
    # classification below uses only current active closed exterior.
    historical=next(s for s in __import__('bpy').data.scenes if s.name.startswith('35 |'));choose(historical)
    rows=[]
    for az,el in VIEWS:
      B=frame(az,el)
      for si in 'RL':
        V=np.concatenate([mesh(historical.objects['D48 | '+role+' '+si])[0] for role in ('Scleral volume','Corneal shell')]);rows.append((az,el,si,B,grid_for(V,B,.00012,.0025),None,None))
    return rows

def check_optional(scene,prefix,config_data):
    c=json.loads(Path(config_data).read_text())if isinstance(config_data,(str,Path))else dict(config_data)
    choose(scene);g={k:_read(get(scene,prefix,k))for k in ('Scalp','Brows','Lashes')};K=scene.objects[prefix+' | '+FACE].data.shape_keys.key_blocks
    original={k.name:k.value for k in K if k.name!='Basis'};source=c['baseline_values'];extras=c['optional_states']
    assert original.keys()==(source.keys()|extras.keys()) and all(k in K for k in extras)
    assert source['D33 | Upper cranial volume • posterior balance']==1.
    states=c['states'];rows=[];op=[]
    assert {k:array_sig(v[3])for k,v in g.items()}==c['expected_payload_hashes']
    source_model=np.load(c['source_native_npz'],allow_pickle=False)
    assert {k.split(' | ',1)[-1]:v for k,v in carriers(scene,prefix)[3].marks.items()}==c['expected_carriers']
    def setvals(values):
        for n,v in values.items():K[n].value=float(v)
        choose(scene)
    def pose(st):
        setvals(source|{k:0. for k in extras}|st)
    try:
      for key,setting in extras.items():
       state_ids=setting['state_ids'];assert all(states[i].get('D33 | Upper cranial volume • posterior balance',1.)==1. for i in state_ids)
       for i in state_ids:
        pose(states[i]);base=role_data(scene,prefix);V,T=base[FACE];assert np.array_equal(V,source_model[FACE+'__state_'+str(i)+'__P'])and np.array_equal(T,source_model[FACE+'__T'])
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
            rows.append(row);print('D54_FINAL_CONTACT',row,flush=True)
            if any(not x['native_host_exact']or x['bad_segments']for x in rep.values()):return {'decision':'HOLD','states':rows}
        K[key].value=0.
      # Actual eye first-hit visibility on selected independent max dose; no
      # old geometric changes assumed. Root/auditor owns full optics gate.
      gr=fixed_grids()
      for key,setting in extras.items():
        for i in setting.get('opacity_state_ids',[]):
            pose(states[i]);base=active_context(native_inputs(scene,prefix),gr);cached=[]
            for az,el,side,B,grid,m,d in base:
                v=m>0;u=np.zeros_like(v);q=np.zeros_like(v)
                for k,(P,R,_,_) in g.items():
                    _,h,_=coverage((P,R),B,grid,d,d,v,v);u|=h
                    if k=='Brows':
                        _,q,_=coverage((P[1300:],R[1300:]),B,grid,d,d,v,v)
                cached.append((u,q))
            for dose in setting.get('opacity_doses',[1.]):
                K[key].value=float(dose);target=base if dose==0. else active_context(native_inputs(scene,prefix),gr)
                for (a,b,(cov0,new0)) in zip(base,target,cached):
                    az,el,side,B,grid,m,d=a;mm,dd=b[-2:];v=m>0;vv=mm>0
                    same=np.array_equal(m,mm)and np.array_equal(d,dd)
                    if same:cov1,new1=cov0,new0
                    else:
                        cov1=np.zeros_like(v);new1=np.zeros_like(v)
                        for k,(P,R,_,_) in g.items():
                            _,z,_=coverage((P,R),B,grid,dd,dd,vv,vv);cov1|=z
                            if k=='Brows':_,new1,_=coverage((P[1300:],R[1300:]),B,grid,dd,dd,vv,vv)
                    add=cov1&~cov0;row={'key':key,'state':i,'dose':dose,'view':[az,el,side],'first_hit_arrays_exact':bool(same),'new_common_ap_cover':int((add&v&vv).sum()),'new_common_ip_cover':int((add&(m>=2)&(mm>=2)).sum()),'pupil_cover':int((cov1&(mm==3)).sum()),'new_tier_AP':int((new1&vv).sum()),'new_tier_IP':int((new1&(mm>=2)).sum()),'new_tier_pupil':int((new1&(mm==3)).sum()),'first_hit_delta':{str(x):int((mm==x).sum()-(m==x).sum()) for x in (1,2,3)}};op.append(row)
                    print('D54_FINAL_APERTURE',row,flush=True)
                    if any(row[k]for k in ('new_common_ap_cover','new_common_ip_cover','pupil_cover','new_tier_AP','new_tier_IP','new_tier_pupil')):return {'decision':'HOLD','states':rows,'opacity':op}
            K[key].value=0.
    finally:setvals(original)
    assert original=={k.name:k.value for k in K if k.name!='Basis'} and {k:array_sig(_read(get(scene,prefix,k))[3])for k in g}==c['expected_payload_hashes']
    return {'decision':'PASS','states':rows,'opacity':op,'payload_hashes':{k:array_sig(v[3])for k,v in g.items()},'limit':'Only explicitly specified compatible static nonstacked states; inherited baseline certificates and ordered host exactness; no dynamics.'}
