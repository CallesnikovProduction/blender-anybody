#!/usr/bin/env bash
# Controlled portrait render. Args: BLEND RENDERER RIG OUTPUT SCENE_INDEX PREFIX [take ...]
set -euo pipefail
mdl=$1; renderer=$2;rig=$3;out=$4;idx=$5;prefix=$6;shift 6
opts=();if (($#));then opts=(--takes "$@");fi
face="$prefix | FaceFit and folded lid margins";support="$prefix | Cranial vault and cervical support";eye=();optic=(--optical)
for part in 'Scleral volume' 'Iris diaphragm' 'Pupil baffle';do for side in R L;do eye+=("$prefix | $part $side");done;done
for side in R L;do optic+=("$prefix | Corneal shell $side");done
blender -b --factory-startup --disable-autoexec "$mdl" --threads 2 --python-exit-code 1 --python "$renderer" -- --scene-index "$idx" --face "$face" --head "$support" --eye "${eye[@]}" "${optic[@]}" --presets "$rig" --out "$out" "${opts[@]}"
