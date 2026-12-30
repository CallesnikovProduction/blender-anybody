# Reproduce the editable portrait experiment

Blender 4.3.2, a separately authorized native DAY-2-9 full/compact input and fresh private
output directory are required. The tracked model is NOT the input for this cycle. No
reference media is needed by these procedural modules. Verify both source files against
their delivery receipt before running; never modify them in place. All witness JSON and
native outputs are local/private, not files to commit.

Run from repository root. Set FULL, PRIOR_COMPACT, and W to absolute approved paths.

```bash
T=tools/day-2-10
mkdir -p "$W/qa"
INPUT_SHA=$(sha256sum "$FULL" | cut -d' ' -f1)
for edition in full compact; do
  if [ "$edition" = full ]; then src="$FULL"; else src="$PRIOR_COMPACT"; fi
  blender -b --disable-autoexec "$src" -t 1 --python-exit-code 1 \
    --python tools/day-2-7/portrait_guard.py -- "$W/qa/$edition-prior.json"
  blender -b --disable-autoexec "$src" -t 1 --python-exit-code 1 \
    --python tools/day-2-5/groom_signature.py -- "$W/qa/$edition-prior-groom.json"
done

# Separate native witnesses for selected groom and experimental cup.
for role in groom cup; do
  if [ "$role" = groom ]; then
    component="$T/groom/d210_restyle_groom_v2.py:restyle_scalp"
  else
    component="$T/anatomy/ocular_cup_guarded.py:apply_ocular_cup"
  fi
  blender -b --disable-autoexec --factory-startup -t 2 --python-exit-code 1 \
    --python "$T/integration/assemble_D210.py" -- "$FULL" "$W/$role-witness.blend" \
    --expected-sha "$INPUT_SHA" --presets "$T/lighting/freeze-D210-portrait-adaptive32.json" \
    --component "$component"
done
blender -b --disable-autoexec "$W/groom-witness.blend" -t 1 --python-exit-code 1 \
  --python tools/day-2-5/groom_signature.py -- "$W/qa/C1-groom-witness.json"
blender -b --disable-autoexec "$W/cup-witness.blend" -t 1 --python-exit-code 1 \
  --python tools/day-2-7/portrait_guard.py -- "$W/qa/guarded-cup-native-witness.json"

blender -b --disable-autoexec --factory-startup -t 2 --python-exit-code 1 \
  --python "$T/integration/assemble_D210.py" -- "$FULL" "$W/full-raw.blend" \
  --expected-sha "$INPUT_SHA" --presets "$T/lighting/freeze-D210-portrait-adaptive32.json" \
  --component "$T/groom/d210_restyle_groom_v2.py:restyle_scalp" \
  --component "$T/integration/optional_guarded_cup.py:add_guarded_cup" \
  --component-report "$W/components.json"

blender -b --disable-autoexec --factory-startup -t 2 --python-exit-code 1 \
  --python "$T/integration/compact_D210.py" -- "$W/full-raw.blend" "$W/compact-raw.blend" \
  --expected-sha "$(sha256sum "$W/full-raw.blend" | cut -d' ' -f1)" \
  --prior-full "$W/qa/full-prior.json" --prior-compact "$W/qa/compact-prior.json"

python "$T/integration/scrub_D210_ui.py" "$W/full-raw.blend" "$W/full.blend"
python "$T/integration/scrub_D210_ui.py" "$W/compact-raw.blend" "$W/compact.blend"
```

The scrubber requires Python zstandard and the validated Blender 4.3 SDNA layout,
rejecting other layouts. Native scene serialization need not be byte-identical across
rebuilds. Compare evaluated arrays and saved layers, not just file size.

For final QA generate the native manifests, groom signatures and layer controls from the frozen editions. The separate cup witness uses the replacement sclera callable, not the optional-layer wrapper.

```bash
for edition in full compact; do
  src="$W/$edition.blend"
  blender -b --disable-autoexec "$src" -t 1 --python-exit-code 1 \
    --python tools/day-2-7/portrait_guard.py -- "$W/qa/$edition-final.json"
  blender -b --disable-autoexec "$src" -t 1 --python-exit-code 1 \
    --python tools/day-2-5/groom_signature.py -- "$W/qa/$edition-final-groom.json"
  blender -b --disable-autoexec "$src" -t 1 --python-exit-code 1 \
    --python "$T/integration/d210_layer_check.py" -- "$W/qa/$edition-final-layers.json"
done
python "$T/integration/d210_release_qa.py" --witness "$W/qa" \
  --compact "$W/compact.blend" --full "$W/full.blend" \
  --groom-restyled --material-role 'Scalp • strand groom' \
  --groom-witness "$W/qa/C1-groom-witness.json" \
  --cup-experiment-witness "$W/qa/guarded-cup-native-witness.json" \
  --out "$W/final-qa.json"

SHA=$(sha256sum "$W/compact.blend" | cut -d' ' -f1)
D210_PRESET=freeze-D210-portrait-adaptive32.json bash "$T/lighting/run_portrait.sh" \
  "$W/compact.blend" "$T/lighting" 16 D210 "$W/render-bare" "$SHA" \
  --takes 13_head_front_window 20_head_front_clay 23_head_neg90_clay 26_head_rear_clay
D210_PRESET=freeze-D210-portrait-adaptive32.json bash "$T/lighting/run_portrait.sh" \
  "$W/compact.blend" "$T/lighting" 16 D210 "$W/render-dressed" "$SHA" \
  --groom 'D210 | Scalp • strand groom' 'D210 | Lashes • strand groom' 'D210 | Brows • strand groom' \
  --takes 13_head_front_window 14_head_neg35_window 30_head_neg90_rim
```

The last rim take is optional; a matched stand-alone selected C1 trial is also a
bounded geometry/material witness, but label it as such. `surface/exit_map.py` and
`surface/portrait_eye_border.py` provide model-only coverage and controlled image probes.
Pass explicit source/preset hashes, scene and object names; the key swap must not
change pose or aperture. The unlit role map is not a radiance prediction. Do not
promote the cup experiment based on one lighting condition.

Historical B must remain active on open. The four view layers and their purpose are
described in the [inspection guide](../../../review/DAY-2-10/HOW-TO-CHECK.md).
