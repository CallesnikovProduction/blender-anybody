#!/usr/bin/env bash
set -euo pipefail
# Exact model-only controlled witness. Usage: MODEL RENDERER RIG OUTPUT B|F2|candidate [takes ...]
model=$1; renderer=$2; rig=$3; out=$4; role=$5; shift 5
case "$role" in
 B)
   idx=1; face='ChippaFaceFit'; support='D22 | D22B_IntegratedCervicalSupport'
   eye=('Eye aperture and iris • approximate R' 'Eye aperture and iris • approximate L'); opt=();;
 F2|candidate)
   if [[ "$role" = F2 ]]; then idx=11; face='F25 | FaceFit and folded lid margins'; support='D22 | D22B_IntegratedCervicalSupport'; prefix='Head F25';
   else idx=12; face='D26 | FaceFit and folded lid margins'; support='D26 | Cranial vault and cervical support'; prefix='D26'; fi
   eye=();opt=(--optical);for part in 'Scleral volume' 'Iris diaphragm' 'Pupil baffle'; do for side in R L; do eye+=("$prefix | $part $side"); done; done
   for side in R L; do opt+=("$prefix | Corneal shell $side"); done;;
 *) echo 'unknown role' >&2; exit 2;;
esac
only=(); if (($#)); then only=(--takes "$@");fi
mkdir -p "$out"
blender -b --factory-startup --disable-autoexec "$model" --threads 2 --python-exit-code 1 --python "$renderer" -- --scene-index "$idx" --face "$face" --head "$support" --eye "${eye[@]}" "${opt[@]}" --presets "$rig" --out "$out" "${only[@]}"
