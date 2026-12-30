# DAY-3-6 · Native continuity and static expression

Use the authorized exact DAY-3-5 native archive (both editions contain all
21 historical scenes; use **Scene 20** as the accepted neutral source,
not rejected Scene 21). The source branch is unmerged. Do not change main.

## Components and selection
- Anatomy: closed-lip reversible bounded static pose. The neutral basis is
  untouched by that key at zero. No oral cavity or expressive rig claim.
- Failed T0: conforming whole-face linear midpoint study. Native mapped
  external-contact gate stopped it, no final T0 file, not selected.
- Neutral N1: same-connectivity screened cotangent and tangent-field
  depth fairing. It preserves protected groups, boundary, nose core,
  lips' closure, all old ordered topology and attributes. A separate
  native key stores the delta.
- Integration: verify both keys together at six actual native states,
  keep N1=1 and purse=0, unless future owner direction changes this.
- Surface: independent copied tissue control graph, unchanged mapped
  source fields and pigment, validates exact planned neutral offsets
  and evaluated attributes. Groom is inherited without remap.

## Private model inputs
The neutral planner consumes a native model-only NPZ containing face
coordinates, native ordered triangles, role indices, corner normals and
protected IDs. It uses the explicit private configuration alongside it.
Run the generic script in a separate authorized working directory with
`native-S20.npz` and `neutral-config.private.json`; the result is
`neutral-plan.private.json`. Do not commit any private parameters or
generated mappings, source camera registration, or original media.

The component configuration JSON supplies:
`apply_purse: {config: ...}`, `apply_neutral: {plan: ..., selected: 1}`,
`verify_combined: {config: ..., plan: ...}`, and
`apply_tissue: {pose_key: "D36 | Gentle purse • static pose",
strict_neutral: true, neutral_delta: ...}`, where the last vector is
the explicit N1 plan in world coordinates with zero X/Z. Preserve caller
order: purse at old neutral, then neutral, then combined gate and COW.

```sh
T=tools/day-3-6
blender -b --disable-autoexec --factory-startup -t 1 --python-exit-code 1 \
 --python "$T/integration/assemble_D36.py" -- "$SOURCE" "$RAW" \
 --expected-sha "$SOURCE_SHA" \
 --component "$T/anatomy/purse_geometry.py:apply_purse" \
 --component "$T/anatomy/neutral_depth_geometry.py:apply_neutral" \
 --component "$T/anatomy/combined_guard.py:verify_combined" \
 --component "$T/surface/surface_d36.py:apply_tissue" \
 --config "$PRIVATE_COMPONENT_CONFIG" --report "$PRIVATE_REPORT"
python tools/day-2-10/integration/scrub_D210_ui.py "$RAW" "$FINAL" \
 --max-bytes 300000000
```

Cold witness verification uses `portrait_guard.py`, `groom_signature.py`,
`d33_native_contract.py --scenes 20 21 22`, and `d36_release_qa.py`
with sole authorized changed geometry FaceFit, five skin material roles,
no changed curves, no optical changes. Compare all 21 archive snapshots
and cross-edition S22 native arrays exactly. Fixed diagnostic cameras
compare the same source shape at key states; never fit a new camera per
candidate. The explicit expression state script changes key only in
memory and does not alter source files.

Judgment: local continuity improvement, optional static expression, not
identity acceptance. All source-derived observations, private render
boards and native archives delivered separately to the authorized owner.
