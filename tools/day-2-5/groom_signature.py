"""Fingerprint all point and curve attribute bytes of the three authentic Curves datablocks."""
import bpy,array,hashlib,json,sys
from pathlib import Path
assert not bpy.data.libraries and not bpy.data.images
d={}
for o in bpy.data.objects:
 if o.type!='CURVES':continue
 data=o.data
 attrs={}
 for a in data.attributes:
  if len(a.data)==0: continue
  kid={ 'FLOAT_VECTOR':('vector','f',3), 'FLOAT2':('vector','f',2),'FLOAT':('value','f',1),'INT':('value','i',1),'FLOAT_COLOR':('color','f',4),'BYTE_COLOR':('color','f',4),'BOOLEAN':('value','b',1),'INT8':('value','b',1)}.get(a.data_type)
  if kid is None:attrs[a.name]=[a.data_type,a.domain,len(a.data),'not serialized'];continue
  f,t,m=kid
  values=array.array(t,[0])*(m*len(a.data));a.data.foreach_get(f,values)
  attrs[a.name]=[a.data_type,a.domain,len(a.data),hashlib.sha256(values.tobytes()).hexdigest()]
 d[o.name]={'attributes':attrs,'matrix':[list(row) for row in o.matrix_world],'curves':len(data.curves),'points':len(data.points),
 'scenes':sorted(s.name for s in bpy.data.scenes if o.name in s.objects)}
Path(sys.argv[-1]).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
