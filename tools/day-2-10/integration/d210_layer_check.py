"""Read-only native Scene16 layer/visibility verification after reopen."""
import bpy,json,sys
from pathlib import Path
s=next(x for x in bpy.data.scenes if x.name.startswith('16 |'))
names=('Daylight | dressed study','Daylight | no groom','Clay | bare head','Daylight | guarded cup experiment');assert set(x.name for x in s.view_layers)==set(names)
def graph(lc,excluded=False):
 ex=excluded or lc.exclude
 yield lc.name,ex
 for ch in lc.children:yield from graph(ch,ex)
res={x.name:dict(graph(x.layer_collection)) for x in s.view_layers}
grooms=['D210 | '+x+' • native groom' for x in ('Scalp','Lashes','Brows')];cornea='D210 | Corneal shell pair'
for n in names:
 g=res[n]
 assert g['D210 | Optional guarded scleral experiment']==(n!=names[3])
 assert g['D210 | Scleral volume pair']==(n==names[3])
 for h in grooms:assert g[h]==(n!=names[0]),(n,h)
 assert g[cornea]==(n==names[2]),(n,cornea)
 assert g['D210 | Preserved face and lids']==False
 assert (s.view_layers[n].material_override is not None)==(n==names[2])
Path(sys.argv[-1]).write_text(json.dumps({'scene':s.name,'layers':{n:{'groom_visible':n==names[0],'cornea_visible':n!=names[2],'guarded_experiment_only':n==names[3],'renderable_objects':sum(not q for q in res[n].values())} for n in names},'active_at_open':bpy.context.scene.name},ensure_ascii=False,indent=2))
