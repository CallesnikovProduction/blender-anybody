"""Fingerprint a saved reference scene without exporting coordinates or paths."""
import argparse
import hashlib
import json
import struct
import sys
import bpy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-prefix", default="01 |")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    scenes = [s for s in bpy.data.scenes if s.name.startswith(args.scene_prefix)]
    if len(scenes) != 1:
        raise RuntimeError("Scene prefix must identify one scene")
    scene = scenes[0]
    bpy.context.window.scene = scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    digest = hashlib.sha256()
    count = 0
    for obj in sorted(scene.objects, key=lambda x: x.name):
        if obj.type != "MESH":
            continue
        ev = obj.evaluated_get(depsgraph)
        mesh = ev.to_mesh()
        try:
            mesh.calc_loop_triangles()
            name = obj.name.encode("utf-8")
            digest.update(struct.pack("<I", len(name)) + name)
            digest.update(struct.pack("<II", len(mesh.vertices), len(mesh.loop_triangles)))
            for vertex in mesh.vertices:
                digest.update(struct.pack("<3d", *(ev.matrix_world @ vertex.co)))
            for tri in mesh.loop_triangles:
                digest.update(struct.pack("<3I", *tri.vertices))
            count += 1
        finally:
            ev.to_mesh_clear()
    if not count:
        raise RuntimeError("No reference meshes")
    print("REFERENCE_SCENE " + json.dumps({"mesh_count": count, "sha256": digest.hexdigest()}, sort_keys=True))


if __name__ == "__main__":
    main()
