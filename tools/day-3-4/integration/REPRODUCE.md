# DAY-3-4 · Portrait character: native replay

Blender 4.3.2, CPU Cycles. Start from the independently verified DAY-3-3
full/compact archive (Scene 19). Never start from the historical Scene 01
or the different isolated experiments in 17/18. The builder creates Scene 20,
keeps all 19 historical scenes unchanged, keeps Scene 01/B as the open-time
control, and never overwrites the approved input.

The selected hairstyle uses G1 as an authored editable strand style, with
no inferred hidden anatomy or calibrated subject haircut. G2 is a separate
native experiment. The surface fallback creates scene-owned, independently
editable M2-equivalent tissue and makeup controls, with no claimed visual
change. The original eye construction and prior native face geometry remain
unchanged. No private references, source-specific fields, registrations, native
binary models or comparison output are tracked in Git.

## Native production and closure

The exact private configuration is provided separately to the authorized
owner. The first stage contains the `apply_hair_style` entry (nested config
object), the second stage contains `apply_tissue` with `variant: "fallback"`
and any verified optional appearance component indicated in the release
decision. The configuration is a local input, not a tracked fixture.

Work from the repository root and repeat independently for the full and
compact editions, passing the correct SHA-256 and unique output filename.
The following shows the first stage:

```sh
T=tools/day-3-4
blender -b --disable-autoexec --factory-startup -t 1 --python-exit-code 1 \
  --python "$T/integration/assemble_D34.py" -- "$SOURCE" "$G1" \
  --expected-sha "$SOURCE_SHA" \
  --component "$T/groom/d34_layered_hair_g1.py:apply_hair_style" \
  --config "$PRIVATE_G1_CONFIG" --report "$PRIVATE_G1_REPORT"
blender -b --disable-autoexec --factory-startup -t 1 --python-exit-code 1 \
  --python "$T/integration/complete_D34.py" -- "$G1" "$RAW" \
  --expected-sha "$G1_SHA" \
  --component "$T/surface/regional_tissue.py:apply_tissue" \
  --config "$PRIVATE_TISSUE_CONFIG" --report "$PRIVATE_TISSUE_REPORT"
python tools/day-2-10/integration/scrub_D210_ui.py "$RAW" "$FINAL" --max-bytes 300000000
```

The same `complete_D34.py` may accept a separate approved local brow-only
config and `groom/d34_brow_body.py:apply_brow_style` after the fallback
stage. Do not mix in failed geometry, regional complexion or pigment studies.
Historical graph mutations and accidental geometry changes are release blockers.
The local optional diagnostic paths are intentionally not default values.

## Verification

Run the exact cold native witness script for each final edition. Historical
prior witnesses come from the ancestor archives via
`tools/day-2-7/portrait_guard.py` and `tools/day-2-5/groom_signature.py`.
Generate the component-free isolated transport via `assemble_D34.py` with no
components; use the same cold scripts and
`tools/day-3-3/integration/d33_native_contract.py` for scenes 19 and 20.
Preserve private witnesses outside Git. Their release contract comparison is
`d34_release_qa.py`. Only explicitly approved geometry, material and groom roles
can differ from the transport, and both editions must have identical
Scene 20 native witness/Curves/attribute payloads; zero external resources.

The fixture `lighting/freeze-D34-feature64raw.json` is generic model-space
diagnosis (not a calibrated source camera). Reuse previous portrait cameras
and exact same sidecar when comparing versions. Real-source registration is
private and approximate. Never locally warp the reference or report numerical
likeness scores. Native G1 root/scalp contact and existing aperture verification
are mandatory. Native geometry and static groom contact gates do not establish
animated deformation or portrait identity.

Open Scene 20 / `Daylight | dressed study` for the styled portrait,
`Clay | bare head` for unchanged anatomy. The historical scene B remains a
control and opens by design. Use the independent D34 makeup/tissue controls
for new edits; never edit shared historical D33 controls.
