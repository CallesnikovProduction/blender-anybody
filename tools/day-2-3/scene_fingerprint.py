"""Read-only mesh/scene report for Blender 4.3.2. No input media or autoexec needed.

blender -b --disable-autoexec INPUT.blend --python-exit-code 1 \
    --python scene_fingerprint.py -- OUTPUT.json
"""
import bpy
import collections
import hashlib
import json
from pathlib import Path
import struct
import sys
from mathutils.bvhtree import BVHTree

output = Path(sys.argv[sys.argv.index("--") + 1])
results = {}
class Data:
    def __init__(self, obj, depsgraph):
        self.obj = obj
        self.evaluated = obj.evaluated_get(depsgraph)
        mesh = self.evaluated.to_mesh()
        try:
            self.pos = [self.evaluated.matrix_world @ v.co for v in mesh.vertices]
            self.poly = [tuple(p.vertices) for p in mesh.polygons]
            mesh.calc_loop_triangles()
            self.tri = [tuple(t.vertices) for t in mesh.loop_triangles]
        finally:
            self.evaluated.to_mesh_clear()
        self.tree = BVHTree.FromPolygons(self.pos, self.tri, all_triangles=True)

    def report(self):
        coords = hashlib.sha256()
        for v in self.pos:
            coords.update(struct.pack("<3f", *v))
        topology = hashlib.sha256()
        edge = collections.defaultdict(list)
        for f in self.poly:
            topology.update(struct.pack("<I", len(f)))
            topology.update(struct.pack("<"+"I"*len(f), *f))
            for a,b in zip(f, f[1:]+f[:1]):
                edge[tuple(sorted((a,b)))].append(a < b)
        winding_conflicts = sum(1 for s in edge.values() if len(s)==2 and s[0] == s[1])
        open_edges = [e for e,s in edge.items() if len(s)==1]
        areas = [(self.pos[b]-self.pos[a]).cross(self.pos[c]-self.pos[a]).length/2 for a,b,c in self.tri]
        collision = [(i,j) for i,j in self.tree.overlap(self.tree) if i<j and not(set(self.tri[i])&set(self.tri[j]))]
        return dict(vertices=len(self.pos), triangles=len(self.tri),polygons=len(self.poly),
                    coordinate_fingerprint=coords.hexdigest(),topology_fingerprint=topology.hexdigest(),
                    open_edges=len(open_edges), winding_conflicts=winding_conflicts,
                    nonmanifold_edges=sum(len(s)>2 for s in edge.values()),
                    min_area_nominal_mm2=round(min(areas)*1e6,8), nonadjacent_intersections=len(collision),
                    bounding_span_nominal_mm=[round((max(v[i] for v in self.pos)-min(v[i] for v in self.pos))*1000,6) for i in range(3)],
                    shape_keys={k.name:k.value for k in self.obj.data.shape_keys.key_blocks} if self.obj.data.shape_keys else {})

def candidates(scene):
    def is_main(o):
        return o.type=="MESH" and (o.name=="ChippaFaceFit" or o.name.startswith(("D22 |", "EXP C |","D23 |","EXP D |")) or o.name in ("GenericCraniumClosure","GenericNeckShoulderWitness"))
    return [o for o in scene.objects if is_main(o)]

def contact(left,right):
    # Exclude triangles that meet exactly at the inherited coordinate-matched seam.
    disjoint = [(i,j) for i,j in left.tree.overlap(right.tree)
                if min((left.pos[a]-right.pos[b]).length for a in left.tri[i] for b in right.tri[j])>1e-6]
    return len(disjoint)

active = bpy.context.scene.name
for sc in bpy.data.scenes:
    bpy.context.window.scene=sc
    depsgraph=bpy.context.evaluated_depsgraph_get()
    structs=[Data(o,depsgraph) for o in candidates(sc)]
    solids={d.obj.name:d.report() for d in structs}
    contacts=[dict(a=a.obj.name,b=b.obj.name,disjoint_intersections=contact(a,b)) for i,a in enumerate(structs) for b in structs[i+1:]]
    guides=next((x for x in sc.collection.children if x.name.startswith("HEAD_GUIDES")),None)
    results[sc.name]=dict(view_layers=list(sc.view_layers.keys()), camera=sc.camera.name if sc.camera else None, units=sc.unit_settings.system,
        solids=solids, contacts=contacts, guide_count=len(guides.all_objects) if guides else 0)

r=dict(version=bpy.app.version_string,active=active,scenes=results, external_paths=list(bpy.utils.blend_paths()),
       images=[i.name for i in bpy.data.images], external_libraries=[l.name for l in bpy.data.libraries],
       text_count=len(bpy.data.texts), weak_count=sum(bool(i.library_weak_reference) for i in bpy.data.user_map()))
output.parent.mkdir(parents=True,exist_ok=True)
output.write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n")
