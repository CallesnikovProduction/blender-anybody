"""One reversible D33 M3 diagnostic: two existing shader defaults only."""
import bpy,sys,json,hashlib
from pathlib import Path
src=Path(bpy.data.filepath);args=sys.argv[sys.argv.index('--')+1:];assert hashlib.sha256(src.read_bytes()).hexdigest()==args[0];out=Path(args[1]);assert not out.exists()
scene=next(s for s in bpy.data.scenes if s.name.startswith('19 |'))
t=bpy.data.node_groups['D33 | Layered living tissue']
mats=set()
for mat in bpy.data.materials:
 if mat.node_tree and any(n.type=='GROUP' and n.node_tree==t for n in mat.node_tree.nodes):mats.add(mat)
assert {m.name for m in mats}=={f'D33 | layered tissue | {n}' for n in ('skin','vermilion','crease')}
allowed={'D33 | '+x for x in ('FaceFit and folded lid margins','Cranial vault and cervical support','External pinna R','External pinna L','Bust underside closure')}
users={o.name for o in bpy.data.objects if any(k.material in mats for k in o.material_slots)}
assert users==allowed and all(len(bpy.data.objects[n].users_scene)==1 and bpy.data.objects[n].users_scene[0]==scene for n in users)
# Check labels plus semantic link origin; no positional guessing.
feather=next(n for n in t.nodes if n.label=='M2: softly feather true vermilion boundary')
assert feather.bl_idname=='ShaderNodeMapRange' and feather.interpolation_type=='SMOOTHSTEP' and feather.clamp
su=feather.inputs['From Max'];assert not su.is_linked and abs(su.default_value-.00205)<1e-8
assert feather.inputs['Value'].links[0].from_node.attribute_name=='D33_LipD'
crease=next(n for n in t.nodes if n.label=='Native closed crease tissue (not black outline)')
assert crease.bl_idname=='ShaderNodeMixRGB'
factor=crease.inputs[0].links[0].from_node;assert factor.bl_idname=='ShaderNodeMath' and factor.operation=='MULTIPLY'
assert factor.inputs[0].is_linked and factor.inputs[0].links[0].from_socket.name=='Crease role'
cs=factor.inputs[1];assert not cs.is_linked and abs(cs.default_value-.68)<1e-6
def value(v):
 if isinstance(v,(str,bool,int,float,type(None))):return v
 if isinstance(v,bpy.types.ID):return (v.bl_rna.identifier,v.name)
 try:return [value(z) for z in v]
 except TypeError:return type(v).__name__
def snapshot():
 out={}
 for group in bpy.data.node_groups:
  if group.bl_idname!='ShaderNodeTree':continue
  out[group.name]={'nodes':{n.name:{'label':n.label,'kind':n.bl_idname,'inputs':[[s.identifier,value(getattr(s,'default_value',None))] for s in n.inputs],
              'outputs':[[s.identifier,value(getattr(s,'default_value',None))] for s in n.outputs]} for n in group.nodes},'links':sorted((l.from_node.name,l.from_socket.identifier,l.to_node.name,l.to_socket.identifier) for l in group.links)}
 return out
before=snapshot();changes=[{'group':t.name,'node_name':feather.name,'label':feather.label,'socket':su.identifier,'before':su.default_value,'after':.003},
 {'group':t.name,'node_name':factor.name,'label':crease.label+' linked multiply','socket':cs.identifier,'before':cs.default_value,'after':.42}]
su.default_value=.003
cs.default_value=.42
after=snapshot()
for change in changes:
 n=change['node_name'];k=change['socket']
 b=before[t.name]['nodes'][n]['inputs'];aa=after[t.name]['nodes'][n]['inputs']
 match=[i for i,q in enumerate(b) if q[0]==k][0]
 assert abs(aa[match][1]-change['after'])<1e-6
 b[match]=aa[match]
assert before==after,'Unexpected other graph/socket/output/link change'
assert bpy.data.node_groups['D33 | Makeup and tissue controls'].nodes['00 Makeup master / 0 = base tissue'].outputs[0].default_value==1.
bpy.ops.wm.save_as_mainfile(filepath=str(out))
assert hashlib.sha256(src.read_bytes()).hexdigest()==args[0]
(out.parent/'changes.json').write_text(json.dumps({'source_sha':args[0],'output_sha':hashlib.sha256(out.read_bytes()).hexdigest(),'changed':changes,'scene_exclusive_material_users':sorted(users),'all_other_shader_nodes_sockets_links_unchanged_in_memory':True},indent=2)+'\n')
