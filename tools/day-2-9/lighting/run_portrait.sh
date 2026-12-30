#!/bin/bash
set -euo pipefail
if (($# < 6)); then echo 'INPUT WORK SCENE_INDEX PREFIX OUTPUT EXPECTED_SHA [--groom names... --takes IDs...]'; exit 2; fi
SCENE=$1
WORK=$2
NUM=$3
PREFIX=$4
OUT=$5
SHA=$6
shift 6
# D29_QUALITY can name the separate pre-frozen 64-spp preset; both pairs must use the same setting.
PRESET=${D29_QUALITY:-freeze-D29.json}
blender -b --disable-autoexec "$SCENE" -t 2 --python-exit-code 1 --python "$WORK/portrait_control.py" -- --scene-index "$NUM" --face "$PREFIX | FaceFit and folded lid margins" --head "$PREFIX | Cranial vault and cervical support" --eye "$PREFIX | Scleral volume R" "$PREFIX | Scleral volume L" "$PREFIX | Iris diaphragm R" "$PREFIX | Iris diaphragm L" "$PREFIX | Pupil baffle R" "$PREFIX | Pupil baffle L" --optical "$PREFIX | Corneal shell R" "$PREFIX | Corneal shell L" --presets "$WORK/$PRESET" --out "$OUT" --expected-sha "$SHA" "$@"
