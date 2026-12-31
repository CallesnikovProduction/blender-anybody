# Optional studio window look

This is an editable native AREA-light study. It does not alter mesh, eye optics, grooming, material, camera, World, exposure or color management. It is not a replacement for the fixed-light validation fixtures. The alternative window direction is an artistic lighting choice, not evidence that the underlying portrait more accurately corresponds to a source.

Use the supplied model-only recipe with `window_direction.py`:

```python
import json
from window_direction import apply_window_look

recipe = json.load(open(recipe_path))
# Explicit target scene and its object-name prefix, not any historical scene.
report = apply_window_look(target_scene, target_prefix, recipe)
# Restore the former light when desired:
restore_report = apply_window_look(target_scene, target_prefix, recipe, reverse=True)
```

Recipe schema: unique target scene prefix, active source view-layer name, explicit Window light object name, source and candidate settings, each with a three-component location, three-component aim target, rectangle width, height and energy. The function checks ownership, prior settings, active dependency graph, unchanged non-key lights, camera and World. No light power or color grading is adjusted in this particular comparison.

In Blender, the Window light remains a standard selectable AREA light. Its Object Transform and Light Data width/height can be manipulated normally. The original source recipe reverses the adjustment; a manually altered light must first match the expected recipe before applying the validated reverse function. The native data includes no source-photo registration or pixels.
