"""Exact cold file/history and component ownership gate for isolated Scene 27.
Input witnesses from portrait_guard.py, groom_signature.py and d33_native_contract.py.
No reference media or personal parameters. JSON witnesses stay in closed project.
"""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('witness',type=Path)
p.add_argument('--candidate-witness',type=Path,required=True);p.add_argument('--candidate-groom',type=Path,required=True);p.add_argument('--candidate-contract',type=Path,required=True)
p.add_argument('--full',type=Path,required=True);p.add_argument('--compact',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
for k in ('geometry','surface','groom','added','removed'):
    p.add_argument('--'+k+'-role',action='append',default=[],help='Exact native role suffix, explicitly reviewed and allowed for '+k)
a=p.parse_args(); load=lambda p:json.loads(p.read_text());r=lambda name:load(a.witness/name)
sg,sm,hair,add,remove=map(set,(a.geometry_role,a.surface_role,a.groom_role,a.added_role,a.removed_role)); all_allowed=sg|sm|hair
O='D39 | '; N='D311 | '; old_optional='Experimental scleral cup'
assert set(add).isdisjoint(remove)
assert sg <= {'FaceFit and folded lid margins'}
assert sm <= {'FaceFit and folded lid margins','Cranial vault and cervical support','External pinna R','External pinna L','Bust underside closure'}
assert hair <= {'Scalp • strand groom','Lashes • strand groom'}
assert not add and not remove, 'No new/remapped role is authorized in this integration'
assert not any(k.startswith(('Corneal shell ','Scleral volume ','Pupil baffle ','Optical axis ','Iris diaphragm ')) for k in all_allowed|add|remove)
assert not any(k.startswith('Iris diaphragm ') for k in sg|hair|add|remove)
assert 'FaceFit and folded lid margins' not in remove
scene=lambda d,n:next(v for k,v in d['scenes'].items() if k.startswith(f'{n:02d} |'))
roles=lambda obj,prefix:{k[len(prefix):]:v for k,v in obj.items() if k.startswith(prefix)}
base_w=r('transport.json');base_g=r('transport-groom.json');base_c=r('transport-contract.json');test_w=load(a.candidate_witness);test_g=load(a.candidate_groom);test_c=load(a.candidate_contract)
base_obj=roles(scene(base_w,27)['objects'],N);test_obj=roles(scene(test_w,27)['objects'],N)
base_detail=roles(base_c['scenes']['27']['objects'],N);test_detail=roles(test_c['scenes']['27']['objects'],N)
assert set(test_obj)==set(base_obj)-remove|add;assert set(test_detail)==set(test_obj)
actual_geom=set();actual_mat=set();actual_groom=set();actual_other=set()
for role in set(base_obj)&set(test_obj):
    x,y=base_obj[role],test_obj[role];u,v=base_detail[role],test_detail[role]
    assert u['type']==v['type'] and u['matrix_world']==v['matrix_world'],(role,'role transform/type drift')
    if x['materials']!=y['materials'] or u['materials']!=v['materials']:actual_mat.add(role);assert role in sm|hair,(role,'material change outside Surface/Groom')
    if x.get('mesh')!=y.get('mesh'):
      # Surface point attributes are checked independently below; existing guard
      # excludes arbitrary new attrs but includes all native coordinates, UVs,
      # material indices and topology. Classify by exact fields.
      mx=x.get('mesh',{});my=y.get('mesh',{})
      geometry_fields=('vertices','triangle_count','local','world','geometry','normals','uv','shape_keys')
      if any(mx.get(k)!=my.get(k) for k in geometry_fields):actual_geom.add(role);assert role in sg,(role,'geometry/UV change outside Anatomy')
      if mx.get('material_indices')!=my.get('material_indices'):assert role in sm|sg,(role,'face material-index delta outside declaration')
    if 'original_mesh' in u:
      for key in ('original_mesh','evaluated_mesh'):
       ox,ny=u[key],v[key]
       for k,q in ox.items():
        if k=='attrs':continue
        if q!=ny[k]:assert role in sg,(role,key,k,'native array/geometry delta')
       olda=ox['attrs'];newa=ny['attrs']
       for attr in set(olda)|set(newa):
        if olda.get(attr)==newa.get(attr):continue
        if attr.startswith(('D33_','d33_','D34_','d34_','D35_','d35_','D36_','d36_','D37_','d37_','D38_','d38_','D39_','d39_','D310_','d310_','D311_','d311_')):
         assert role in sm|sg,(role,key,attr,'custom surface attribute on unowned role')
        else:assert role in sg or (role in sm and attr=='material_index'),(role,key,attr,'prior native attribute changed unexpectedly')
      if u.get('keys')!=v.get('keys'):assert role in sg,(role,'shape key delta outside Anatomy')
    if u.get('curves')!=v.get('curves'):
      actual_groom.add(role);assert role in hair,(role,'curves changed outside Groom')
    # Match non-component properties exactly. Rendering-layer changes are at
    # scene level and verified against the frozen witness across editions.
    ignore={'mesh','materials'}
    if {k:q for k,q in x.items() if k not in ignore}!={k:q for k,q in y.items() if k not in ignore}:actual_other.add(role);assert role in all_allowed,(role,'unexpected noncomponent object change')
assert actual_geom<=sg and actual_mat<=sm|hair and actual_groom<=hair
result=[];new=[]
for edition,fp in [('compact',a.compact),('full',a.full)]:
 old,fin=r(edition+'-prior.json'),r(edition+'-final.json');oc,nc=r(edition+'-prior-groom.json'),r(edition+'-final-groom.json');native=r(edition+'-final-contract.json')
 assert old['version']==fin['version']=='4.3.2' and old['active']==fin['active'] and fin['active'].startswith('01 |')
 assert len(old['scenes'])==26 and len(fin['scenes'])==27
 assert fin['resources']=={'images':0,'libraries':0,'texts':0,'paths':[],'weak_links':0}
 assert all(v==fin['scenes'][k] for k,v in old['scenes'].items()),'historical scene/geometry/material witness changed'
 assert all(nc[k]==v for k,v in oc.items()),'historical curve signature changed'
 assert scene(fin,27)==scene(test_w,27),'final S27 differs from frozen fully integrated render witness'
 current_g=roles(nc,N);assert current_g==roles(test_g,N),'final S27 actual groom differs'
 assert native['scenes']['22']==base_c['scenes']['22'],'S22 accepted original/evaluated attrs mismatch'
 assert native['scenes']['23']==base_c['scenes']['23']
 assert native['scenes']['24']==base_c['scenes']['24']
 assert native['scenes']['25']==base_c['scenes']['25']
 assert native['scenes']['26']==base_c['scenes']['26']
 assert native['scenes']['27']==test_c['scenes']['27'],'S27 native custom attribute mismatch'
 assert native['source_sha']==hashlib.sha256(fp.read_bytes()).hexdigest()
 result.append({'edition':edition,'sha256':native['source_sha'],'bytes':fp.stat().st_size,'archives_exact':26,'same_integrated_witness':True,'same_custom_attribute_payload':True,'historical_groom_exact':True,'external_resources':0})
 new.append((scene(fin,27),current_g,native['scenes']['27']))
assert new[0]==new[1]
a.out.write_text(json.dumps({'editions':result,'same_scene27':True,'geometry_roles_actual':sorted(actual_geom),'material_roles_actual':sorted(actual_mat),'groom_roles_actual':sorted(actual_groom),'added_roles':sorted(add),'removed_roles':sorted(remove),'other_roles_actual':sorted(actual_other),'optics_I_geometry_exact':True,'iris_pigment_roles':sorted(actual_mat&{'Iris diaphragm L','Iris diaphragm R'})},indent=2,ensure_ascii=False)+'\n')
