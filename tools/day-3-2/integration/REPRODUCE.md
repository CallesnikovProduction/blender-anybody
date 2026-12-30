# DAY-3-2 · Reproduce the bounded native anterior assembly study

Blender 4.3.2. A separately authorized DAY-3-1 full and compact native archive is
required. The tracked DAY-2-5 file is not the source. The two inputs must agree on
scene 16, accepted I/C1, and preserve the scene 17 width study. Use new local output
paths and verify the actual input SHA. This cycle changes only ocular components
on an isolated Scene18 copied from S16; the old optional cup remains in S16/S17.
This avoids displaying an old alternative sclera together with redesigned cornea.

## Build

The Anatomy callable apply_anterior_eye receives explicit local configuration.
The rejected initial pilot is included as an alternative algorithm with a real
guarded no-go; do not execute it as a release. Private native-field values are not
in Git. The owner may inspect the editable delivered .blend directly. To rebuild
the selected experiment, supply the authorized native-field configuration as an
object keyed by apply_anterior_eye with a nested config object. The fields define
bounds and contact tolerance in model metres, not measurements of a real subject:
max_ring_migration, outer_anchor, inner_anchor, front_anchor, angular_guard_cols,
min_chamber_m, target_chamber_m, max_annulus_advance_m, probe_posterior_m,
root_seat_margin_m, max_root_seat_m, min_cornea_thickness_m,
max_seam_angle_growth_deg. Do not increase bounds after a failed gate.

    T=tools/day-3-2
    blender -b --disable-autoexec --factory-startup -t 1 --python-exit-code 1 --python "$T/integration/assemble_D32.py" -- "$INPUT" "$RAW" --expected-sha "$INPUT_SHA" --component "$T/anatomy/anterior_eye.py:apply_anterior_eye" --config "$PRIVATE_COMPONENT_CONFIG" --report "$NEW_COMPONENT_REPORT"
    python tools/day-2-10/integration/scrub_D210_ui.py "$RAW" "$FINAL" --max-bytes 300000000

Run both editions separately from their respective approved archives; no Append
links or merges of differing histories. The known 4.3 scrub touches only checked
UI fields. If this check fails, stop and examine the private local input, do not
force broad byte substitutions or alter the authorized archive.

## Validate

Produce old/new cold witness JSON with existing native tools
tools/day-2-7/portrait_guard.py and tools/day-2-5/groom_signature.py for each
edition, naming files full-prior.json, compact-prior.json, full-final.json,
compact-final.json and corresponding -groom.json.
Also generate native and groom witnesses from the exact independently tested
candidate. The JSON outputs contain native evidence and remain private.

    python "$T/integration/d32_release_qa.py" "$WITNESS" --candidate-witness "$FROZEN_CANDIDATE_WITNESS" --candidate-groom "$FROZEN_GROOM_WITNESS" --full "$FULL_FINAL" --compact "$COMPACT_FINAL" --out "$PRIVATE_VERDICT" --changed-role 'Scleral volume R' --changed-role 'Scleral volume L' --changed-role 'Corneal shell R' --changed-role 'Corneal shell L' --changed-role 'Iris diaphragm R' --changed-role 'Iris diaphragm L'

For Anatomy’s deeper native diagnostic scripts, copy the generic scripts to a
new empty private job directory along with local pilot-config.json (containing the
authorized native-field configuration directly, not wrapped).
They deliberately write local diagnostic JSON/NPZ, not in the clone. Run
native_diagnosis.py on baseline S16 and cold_qa.py and clearance_parity.py on
the frozen Scene18 study. The main callable also checks actual closed volumes,
native skin contact vertex sets, paired interface, root seating, thickness and
intersections before editing.

Generate model-only native section proof from the exact frozen candidate:

    blender -b --disable-autoexec "$TRIAL" -t 1 --python-exit-code 1 --python "$T/integration/ocular_section_extract.py" -- --sha "$TRIAL_SHA" --out "$PRIVATE_SECTIONS" --take 16 D210 --take 18 D32
    python "$T/integration/ocular_section_board.py" "$PRIVATE_SECTIONS" "$PRIVATE_BOARD"

Read [lighting reproduction](../lighting/REPRODUCE.md). The generic Surface
diagnostics consume local exact map/raster data from the existing prior
exit_map.py and frozen model-only fixture. Use compare_paths.py on these local
map folders; do not equate single-ray endpoint classes with image radiance.
The Groom geometry probe uses a fixed model-only ray grid, not refraction or a
continuous swept-hair certificate, and must be paired with the existing static
surface/cornea clearance check. No source imaging/landmarks enter the code.

A successful native file gate is not an optical visual pass or an individual
portrait acceptance. Keep the earlier Scene16 as the approved working basis
unless independent multi-key comparison establishes stronger robustness.
