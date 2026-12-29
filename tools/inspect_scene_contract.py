"""Report a loaded Blender scene's technical readiness, without data or paths.

Run in an isolated Blender process; script arguments go after '--'.
This check does not assess appearance, topology quality, or consent.
"""
import argparse
import json
import sys
from collections import Counter

import bpy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-guides", action="store_true")
    parser.add_argument("--require-self-contained", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    scene = bpy.context.scene
    types = Counter(obj.type for obj in scene.objects)
    guides = bpy.data.collections.get("HEAD_GUIDES")
    paths = bpy.utils.blend_paths(absolute=True, packed=False, local=True)
    file_images = [image for image in bpy.data.images if image.source in {"FILE", "MOVIE", "SEQUENCE", "TILED"}]
    report = {
        "blender": bpy.app.version_string,
        "objects_by_type": dict(sorted(types.items())),
        "has_active_camera": scene.camera is not None,
        "guides_objects": len(guides.all_objects) if guides else 0,
        "external_path_count": len(set(paths)),
        "linked_library_count": len(bpy.data.libraries),
        "file_image_count": len(file_images),
        "packed_image_count": sum(bool(image.packed_files) for image in file_images),
        "movie_clip_count": len(bpy.data.movieclips),
        "text_datablock_count": len(bpy.data.texts),
    }
    print("SCENE_CONTRACT " + json.dumps(report, sort_keys=True))
    if args.require_guides and not report["guides_objects"]:
        raise RuntimeError("HEAD_GUIDES is missing or empty")
    if args.require_self_contained and (report["external_path_count"] or report["linked_library_count"]):
        raise RuntimeError("The scene uses external dependencies")


if __name__ == "__main__":
    main()
