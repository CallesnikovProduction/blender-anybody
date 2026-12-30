# DAY-3-5 · Connected perioral experimental replay

**S20 is the accepted working portrait. S21 is an experimental study, not a
promoted replacement.** Both P0 (conforming linear refinement) and P1
(screened geometric depth) passed bounded native mechanical tests, but failed
independent multi-view visual comparison. The retained experiment is an
editable real mesh and a shape key for P0/P1, not a claim of advancement.

Inputs are the authorized exact DAY-3-4 full or compact native archives,
with Scene 20 accepted. The owner merged D34 PR #10 at source main
`3f0531f59db449307110256f2480aa44a272137686eb951eaf68d4549038376d`.
The historical Scene 01 opens by design. All 20 archived scene witnesses
must remain exact.

## Reproducible private plan
The numerical solver accepts a local model-only NPZ containing evaluated
face coordinates, triangle indices, and material-role indices. Explicit
private configuration controls extent, subdivision and regularization;
generated weights, parent triangles, field offsets, native fingerprints
and any exact reference registration stay outside Git.

```sh
python tools/day-3-5/anatomy/plan_cli.py --native "$PRIVATE_MODEL_NPZ" \
  --config "$PRIVATE_PLAN_CONFIG" --out-plan "$PRIVATE_PLAN" \
  --out-pilot "$PRIVATE_NUMERICAL_PILOT"
```

The solver is a conforming append-only midpoint refinement with a true 3D
cotangent metric and screened depth regularization. A complete frozen tangent
child collar replaces the insufficient first-endpoint-only constraint.
The exact actual native builder rejects bad triangles, nonincident overlap,
changed external contacts, affected stored groom carriers, first-hit class
or hole changes, broken tangent bounds, inherited native array drift, or
unexpected data. It does not set custom normals to hide artifacts.

## Native experiment
Use Blender 4.3.2 and CPU Cycles. The private config supplies function
arguments `apply_perioral: {plan: ..., variant: "P1"}` and
`apply_tissue: {vertex_map: ..., affected: ..., remeasure_lip: false}`.
Replay from each separate approved baseline, never overwrite input:

```sh
T=tools/day-3-5
blender -b --disable-autoexec --factory-startup -t 1 --python-exit-code 1 \
  --python "$T/integration/assemble_D35.py" -- "$SOURCE" "$RAW" \
  --expected-sha "$SOURCE_SHA" \
  --component "$T/anatomy/perioral_geometry.py:apply_perioral" \
  --component "$T/surface/surface_d35.py:apply_tissue" \
  --config "$PRIVATE_COMPONENT_CONFIG" --report "$PRIVATE_COMPONENT_REPORT"
blender -b --disable-autoexec "$RAW" -t 1 --python-exit-code 1 \
  --python "$T/integration/mark_D35_experiment.py" -- \
  --expected-sha "$RAW_SHA" --out "$MARKED_RAW"
python tools/day-2-10/integration/scrub_D210_ui.py "$MARKED_RAW" "$FINAL" \
  --max-bytes 300000000
```

The prior D33/M2 helper is reused; mapped D34 fields are retained with
independent D35 tissue/makeup controls. No cosmetic remeasurement is accepted
to disguise geometry. Preserve existing G1/B1/lashes and their exact native
ordered carrier anchors; no new grooming. All source-derived observations,
private configuration/map and native/comparison artifacts are supplied
separately to authorized owner only.

## Actual verification
Cold Blender archive proof uses existing `portrait_guard.py`,
`groom_signature.py`, and `d33_native_contract.py --scenes 20 21`.
Run `d35_release_qa.py` with only FaceFit geometry and the five skin role
materials authorized; eye, pupil, iris, corneal structures and prior groom
remain exact. Compare independent full/compact Scene 21 witnesses and all 20
historical scenes. Use actual attachment/clearance and fixed aperture-grid
checks. Matched-render evidence uses synthetic broad patch64 fixed fixture;
private approximate source registration remains external.

The critical observation is that even the P0 exact-surface subdivision
introduced a visible shading boundary, and P1 improved local geometry but
did not remove that new boundary. Technical success does not equal artistic
acceptance. Next iteration needs a wider coherent actual surface and a
graded tessellation/normal continuity construction, not another local edge
split or cosmetic masking. No likeness percentage, no claim of photorealism.

For exact cross-edition edge representation, use the optional private
`edge_order` in the replay plan, exported from the already frozen compact
mesh's native ordered edges. The builder checks it is exactly the unique
triangle-edge graph, and verifies Blender actually retained that order.
This avoids nondeterministic inferred edge enumeration; no coordinates,
triangle order, shape keys, masks, attachment data or rendering are changed.
