#!/usr/bin/env bash
# Exact private integration from separately frozen model-only native fibers and approved geometry.
set -euo pipefail
if (( $# != 8 )); then echo 'INPUT_FULL BASE_SHA SYNTHETIC_COMBINED_NPZ SELECTED_VAULT(0|1) NEW_STAGE REPO ROOT_WORK WITNESS_DIR'; exit 2; fi
input="$1";base_sha="$2";curves="$3";use_vault="$4";stage="$5";repo="$6";work="$7"; witnesses="$8"
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$stage"
full_raw="$stage/full-raw.blend"; compact_raw="$stage/compact-raw.blend"
full_clean="$stage/Human-to-3D-DAY-2-9-whole-portrait-full.blend"; compact_clean="$stage/Human-to-3D-DAY-2-9-whole-portrait-geometry.blend"
components=(--component "$work/anatomy/cranial_continuity.py:apply_cranial_continuity" --component "$work/anatomy/ear_relief.py:refine_pinna_relief")
qa_extra=()
if [[ "$use_vault" == 1 ]]; then
  components+=(--component "$work/anatomy/posterior_vault_fair.py:apply_posterior_vault_fair")
  qa_extra+=(--support-witness "$witnesses/fair-approved-witness.json")
elif [[ "$use_vault" != 0 ]]; then exit 2; fi
components+=(--component "$here/restore_frozen_groom.py:restore_frozen_groom")
D29_FROZEN_GROOM="$curves" blender -b --disable-autoexec --factory-startup -t 1 --python-exit-code 1 --python "$here/assemble_portrait.py" -- "$input" "$full_raw" --expected-sha "$base_sha" --presets "$work/lighting/freeze-D29-dress-wide.json" "${components[@]}" > "$stage/build-full.log" 2>&1
full_sha="$(sha256sum "$full_raw" | awk '{print $1}')"
blender -b --disable-autoexec --factory-startup -t 1 --python-exit-code 1 --python "$here/compact_edition.py" -- "$full_raw" "$compact_raw" --expected-sha "$full_sha" --prior-compact "$witnesses/compact-prior.json" --prior-full "$witnesses/full-prior.json" > "$stage/build-compact.log" 2>&1
python "$repo/tools/day-2-5/scrub_blend_ui.py" "$full_raw" "$full_clean" > "$stage/clean-full.log"
python "$repo/tools/day-2-5/scrub_blend_ui.py" "$compact_raw" "$compact_clean" > "$stage/clean-compact.log"
cp "$witnesses/"{full,compact}-prior{,-groom}.json "$stage/"
for label in compact full; do
  F="$compact_clean"; [[ "$label" == full ]] && F="$full_clean"
  blender -b --disable-autoexec -t 1 "$F" --python-exit-code 1 --python "$repo/tools/day-2-7/portrait_guard.py" -- "$stage/$label-final.json" > "$stage/$label-final.log" 2>&1
  blender -b --disable-autoexec -t 1 "$F" --python-exit-code 1 --python "$repo/tools/day-2-5/groom_signature.py" -- "$stage/$label-final-groom.json" > "$stage/$label-final-groom.log" 2>&1
done
python "$here/whole_head_release_qa.py" --witness "$stage" --compact "$compact_clean" --full "$full_clean" --out "$stage/native-qa.json" "${qa_extra[@]}"
sha256sum "$full_clean" "$compact_clean" "$stage/native-qa.json"
