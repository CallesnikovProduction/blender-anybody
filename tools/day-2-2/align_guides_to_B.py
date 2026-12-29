"""Integration-only: sync A's unverified cervical reference to B's real bridge, without moving any guide on the face.
Invoke align_support_guides(bpy.data.objects['D22B_IntegratedCervicalSupport'], bpy.data.collections['HEAD_GUIDES']).
Pass master-selected names explicitly. Saves no file. Shape key C must be zero (B display expected).
"""
import bpy
from mathutils import Vector
from math import atan2,pi
def align_support_guides(support,guides):
 root=list(guides.all_objects)
 rings=[o for o in root if o.name.startswith('G | neck inlet |')]
 marks=[o for o in root if o.name.startswith('G | neck inlet centre')]
 if len(rings)!=1 or len(marks)!=1:raise RuntimeError('Expected exactly one A inlet curve and one A inlet centre marker')
 group=next(g for g in support.vertex_groups if g.name.startswith('Socket_boundary_'))
 contact=[support.matrix_world@v.co for v in support.data.vertices if any(g.group==group.index for g in v.groups)]
 cx,cy=.00021548,.0435;rx,ry=.0577,.0545
 contact.sort(key=lambda p:atan2(-(p.y-cy)/ry,(p.x-cx)/rx)%(2*pi));center=sum(contact,Vector())/len(contact)
 ob=rings[0]; d=ob.data;d.splines.clear();s=d.splines.new('POLY');s.points.add(len(contact)-1)
 for p,v in zip(s.points,contact):p.co=(*v,1)
 s.use_cyclic_u=True;ob.name='G | neck inlet | B socket merge PROVISIONAL';ob['basis']='Exact welded B cut boundary, generic comparison datum, not a landmark from a photo'
 marker=marks[0]; v=[p.co.xyz for s in marker.data.splines for p in s.points]
 old=(Vector([min(p[k] for p in v) for k in range(3)])+Vector([max(p[k] for p in v) for k in range(3)]))*.5
 for s in marker.data.splines:
  for p in s.points:p.co=(*(p.co.xyz-old+center),1)
 marker.name='G | neck inlet centre | B socket PROVISIONAL';marker['basis']='Mean of B indexed socket boundary, not a measured atlas axis'
 return len(contact)
