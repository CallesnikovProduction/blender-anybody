# DAY-3-3 · Native identity reconstruction replay

Blender 4.3.2, CPU Cycles. The native source is the separately authorized exact
DAY-3-2 full or compact archive, **not** the older tracked Git model. The selected
working root is Scene 16, I/H/C1, and its previous alternatives remain in scenes
17/18. Scene 19 is the isolated new portrait. The historical B at scene 01 stays
the open-time scene. A build command creates a new file, never overwrites source.

## Build and reproducibility contract

The new release uses a closed authored native-field configuration, delivered
separately where authorized. The local JSON object contains these callable
entries, each with a nested config object where required:

- `apply_anatomy`: bounded cranial deformation, model-space native scale.
- `apply_surface`: selected M2 tissue/makeup control values.
- `apply_groom`: selected G2 brow/lash procedural style/seed.
- `apply_scalp_rebind`: historical scene index and object prefix (16, D210).

Build from each approved edition independently, with the respective SHA and
unique local output path. Work from the repository root (`T=tools/day-3-3`).

```sh
blender -b --disable-autoexec --factory-startup -t 1 --python-exit-code 1 \
  --python "$T/integration/assemble_D33.py" -- "$INPUT" "$RAW" \
  --expected-sha "$INPUT_SHA" \
  --component "$T/anatomy/cranial_mass.py:apply_anatomy" \
  --component "$T/surface/surface_d33_m2.py:apply_surface" \
  --component "$T/groom/d33_facial_groom.py:apply_groom" \
  --component "$T/groom/d33_scalp_rebind.py:apply_scalp_rebind" \
  --config "$PRIVATE_COMPONENT_CONFIG" --report "$NEW_PRIVATE_COMPONENT_REPORT"
python tools/day-2-10/integration/scrub_D210_ui.py "$RAW" "$FINAL" --max-bytes 300000000
```

The selected cranial field changes only the native face/support meshes using
relative shape keys; the old topology, UV, contact roles and eye geometry are
preserved. Surface copies only scene-exclusive material assignments and new
rest-space attributes. M2 has one editable shared tissue graph and distinct
Makeup controls. Groom reconstructs individually rooted native brows/lashes and
rebinds the previous scalp Curves to the new evaluated carrier, with explicit
triangle/barycentric/local-frame attachments, unchanged free lengths and
physical margin checks. Components operate after the preceding geometry
update, in one isolated scene only. Unchanged previous scenes and old assets
must never receive edited nodes or data.

Lower-third B and its gentler B2 are alternative technical studies, **not**
accepted default changes. Their `apply_lower_third` callables in `lower_third.py`
and `lower_gentle.py` respectively may be applied immediately after the cranial
callable to a **separate diagnostic copy** with a separate approved local
config. Each includes the guarded selected-state normal-fan repair in
`normal_repair.py`. Do not mix them or assume their custom normals work at other
shape-key values. Preserve the A file as the true fallback. The prior M1 and
G1 algorithms are provided for local comparison, not default styling. The
M3 diagnostic in `surface/apply_M3_diagnostic.py` takes the exact local M2
composite and a new output, changes only two checked shader socket defaults
and saves a separate local proof. It softened the existing border modestly
but did not remove the angular native lip contour or closure shadow, so is
**not** part of the selected build. Its command is `blender -b --disable-autoexec
"$M2_COMPOSITE" --python-exit-code 1 --python
"$T/surface/apply_M3_diagnostic.py" -- "$M2_SHA" "$NEW_M3_PROOF"` (one line,
closed diagnostic output only; the script writes local change provenance). No
source-specific camera annotations, native field configuration, identity
passport data, binary models, source photos/videos or local diagnostic outputs
are included in Git.

## Cold native verification

Generate new native witnesses from each prior/final edition with the existing
`tools/day-2-7/portrait_guard.py` and `tools/day-2-5/groom_signature.py`, with
`-- OUTPUT.json` and `--disable-autoexec --python-exit-code 1`. Name them in the
working witness folder as `compact-prior.json`, `full-prior.json`,
`compact-final.json`, `full-final.json` and corresponding `-groom.json`.
Generate the component-free isolated transport with the same builder, no
components/config. Record its cold witnesses as `transport-prior.json`,
`transport-prior-groom.json`, and use the new native contract for transport,
final editions, and exact tested composite. Its arguments include explicit
hash and output:

```sh
blender -b --disable-autoexec "$FILE" -t 1 --python-exit-code 1 \
  --python "$T/integration/d33_native_contract.py" -- \
  --expected-sha "$FILE_SHA" --out "$NEW_LOCAL_CONTRACT"
```

Name the transport and release contracts `transport-contract.json`,
`full-final-contract.json`, `compact-final-contract.json`. Also supply the
composite candidate's three witness files (native, groom and contract). Run the
lead gate with the explicitly allowed role suffixes:

```sh
python "$T/integration/d33_release_qa.py" "$WITNESS_DIR" \
  --candidate-witness "$CANDIDATE_NATIVE" --candidate-groom "$CANDIDATE_GROOM" \
  --candidate-contract "$CANDIDATE_CONTRACT" --full "$FULL_FINAL" --compact "$COMPACT_FINAL" \
  --out "$LOCAL_RELEASE_VERDICT" \
  --geometry-role 'FaceFit and folded lid margins' \
  --geometry-role 'Cranial vault and cervical support' \
  --surface-role 'FaceFit and folded lid margins' \
  --surface-role 'Cranial vault and cervical support' \
  --surface-role 'External pinna R' --surface-role 'External pinna L' \
  --surface-role 'Bust underside closure' \
  --groom-role 'Scalp • strand groom' --groom-role 'Lashes • strand groom' --groom-role 'Brows • strand groom'
```

Also cold verify physical curve attachment and actual face/optics contact in the
selected Scene 19:

```sh
blender -b --disable-autoexec "$FINAL" -t 1 --python-exit-code 1 \
  --python "$T/groom/d33_attachment_verify.py" -- \
  --scene-index 19 --prefix D33 --expected-sha "$FINAL_SHA" --out "$LOCAL_ATTACH"
blender -b --disable-autoexec "$FINAL" -t 1 --python-exit-code 1 \
  --python "$T/groom/d33_facial_contact_verify.py" -- \
  --scene-index 19 --prefix D33 --expected-sha "$FINAL_SHA" --out "$LOCAL_CONTACT"
```

The anatomy-native pilot and cold alternative scripts deliberately write their
own local JSON/NPZ next to the executable. Copy the modules to a new empty
closed job directory with the approved `cranial-config.json`,
`lower-config.json` or `lower-gentle-config.json` as appropriate before use.
`native_volume.py` examines S16; `cranial_pilot.py` on a component-free S19;
`lower_pilot.py` or `gentle_pilot.py` on the A state. Section board reads
native-structure/cranial-pilot/lower-pilot NPZ. `cold_AB.py` and `cold_AB2.py`
are native alternative gate diagnostics, not required for the selected A
release. All derived diagnostics stay outside the clone.

## Reproduce the actual diagnostic images

Copy the existing renderer `tools/day-2-10/lighting/portrait_compact_control.py`
into a new closed local work directory `W` with the generic
`freeze-D33-portrait-adaptive64raw.json` and `run_portrait64.sh` from D33.
Maintain fixed camera/light/exposure/samples/crop across versions; use the
same single fixture for both historical 16 and new 19. Example selected scene:

```sh
bash "$W/run_portrait64.sh" "$FINAL" "$W" 19 D33 "$NEW_RENDER_DIR" "$FINAL_SHA" \
  --groom 'D33 | Scalp • strand groom' 'D33 | Lashes • strand groom' 'D33 | Brows • strand groom' \
  --takes 13_head_front_window 14_head_neg35_window 15_head_pos35_window
```

For bare gray geometry omit groom and use the existing D210 adaptive32 fixture
with corresponding 20–26 takes. For skin-only reproduce with
`surface/render_surface.sh` and `surface/freeze-D33-skin.json` and the same prior
renderer in `W`; groom macro64 uses the included generic fixture with
`tools/day-2-10/lighting/portrait_control.py`. Compare actual PNGs and sidecar
bytes, not queued or differently sampled previews. The CPU build used raw
adaptive renders; available denoiser support was checked rather than assumed.

To inspect makeup independently, the native group exposes **00 Makeup master /
0 = base tissue**, which can be set to zero in Blender without removing the
skin/lip base. A separate exact proof copy can be rendered with the same recipe:

```sh
blender -b --disable-autoexec "$FINAL" -t 1 --python-exit-code 1 \
  --python "$T/integration/make_makeup_proof.py" -- \
  --expected-sha "$FINAL_SHA" --out "$PRIVATE_OFF_BLEND" --value 0 --report "$LOCAL_OFF_REPORT"
```

For reference-aligned comparisons the generic `extract_mesh.py`,
`fit_projection_generic.py`, `score_projection_generic.py`, `choose_registered.py`
and registered renderer require locally authorized source-derived annotations,
explicit topology anchors and camera envelope. Do not recover hidden anatomy
or claim camera calibration from an approximate fit. The private source-map,
marks, camera-family and selection files are deliberately not shipped via Git;
`make_private_triplets.py` and `make_phone_triplets.py` process separately
supplied local inputs, and their source-containing raster outputs are private.

A successful native gate establishes compatibility and archive preservation,
not full human resemblance. Retain the old eyes and all unresolved limitations.
