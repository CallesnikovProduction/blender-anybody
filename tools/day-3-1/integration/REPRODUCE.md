# Reference-driven contour experiment

Run from repository root with Blender 4.3.2, explicitly authorized private
DAY-2-10 full and compact native files, an empty private output directory,
and the selected local shape configuration supplied separately to the owner.
Get the expected input SHA from the previous delivery receipt, verify before
opening, and never substitute the older tracked Git model. No source imagery is
required to build the geometry. The personalized camera registration is not in
Git. The isolated shape-key variant is experimental; scene 16 remains working.

```bash
T=tools/day-3-1
# Set FULL, COMPACT, CONFIG and W to the owner-authorized absolute paths,
# FULL_SHA and COMPACT_SHA to verified expected SHA-256 values.
mkdir -p "$W/qa"
for edition in full compact; do
  if [ "$edition" = full ]; then input="$FULL"; sha="$FULL_SHA";
  else input="$COMPACT"; sha="$COMPACT_SHA"; fi
  test "$(sha256sum "$input" | cut -d' ' -f1)" = "$sha" || exit 1
  blender -b --disable-autoexec "$input" -t 1 --python-exit-code 1 \
    --python tools/day-2-7/portrait_guard.py -- "$W/qa/$edition-prior.json"
  blender -b --disable-autoexec "$input" -t 1 --python-exit-code 1 \
    --python tools/day-2-5/groom_signature.py -- "$W/qa/$edition-prior-groom.json"
  blender -b --disable-autoexec --factory-startup -t 1 --python-exit-code 1 \
    --python "$T/integration/assemble_D31.py" -- "$input" "$W/$edition-raw.blend" \
    --expected-sha "$sha" --component "$T/anatomy/facial_contour.py:apply_facial_contour" \
    --component "$T/groom/d31_contour_state.py:ensure_open_contour" \
    --config "$CONFIG" --report "$W/$edition-components.json"
  python tools/day-2-10/integration/scrub_D210_ui.py "$W/$edition-raw.blend" \
    "$W/$edition.blend" --max-bytes 300000000
  blender -b --disable-autoexec "$W/$edition.blend" -t 1 --python-exit-code 1 \
    --python tools/day-2-7/portrait_guard.py -- "$W/qa/$edition-final.json"
  blender -b --disable-autoexec "$W/$edition.blend" -t 1 --python-exit-code 1 \
    --python tools/day-2-5/groom_signature.py -- "$W/qa/$edition-final-groom.json"
done
python "$T/integration/d31_release_qa.py" "$W/qa" \
  --require-shape --out "$W/qa/release.json"
```

The shape config is a JSON mapping with `apply_facial_contour` keys
`width_m`, `depth_m`, and `config`; the latter supplies model-space field
bounds, protected roots/contact distance, seam tolerance, and mechanical guards.
The native file already contains the selected shape-key values and can be
inspected/edited without that config. Don't infer personal physical dimensions
from model-space metres. Shape-key values on both surfaces must move together.

Generic canonical and raking-light controls use the existing DAY-2-10 renderer
with prefix D31, scene 17, matching input SHA, identical view/camera and lights
for comparisons. Use `surface/freeze-D31-rake.json` with
`tools/day-2-10/lighting/portrait_compact_control.py` and explicit head/eye/optical
object names (see the DAY-2-10 runner). The `lighting/render_registered.py`
takes a local camera JSON of size, named views, focal scale in pixels and
4-by-4 camera transform (the rotation/translation top three rows), preserving
camera per pair without retuning after deformation. No camera settings fitted
to source photos or source media are included in this repository.

All individual photo comparisons, private witness data and local parameters
remain outside Git. The UI scrubber requires zstandard and validated SDNA
layout; historical signatures, equivalent scene17 and repeated cold render are
the relevant proof, rather than byte-identical serialization on replay.

See [inspection guide](../../../review/DAY-3-1/HOW-TO-CHECK.md).
