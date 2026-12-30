#!/bin/bash
set -euo pipefail
if (($# < 6)); then echo 'INPUT WORK SCENE_INDEX PREFIX OUTPUT EXPECTED_SHA [--head names... --groom names... --takes IDs...]'; exit 2; fi
SCENE=$1; WORK=$2; NUM=$3; PREFIX=$4; OUT=$5; SHA=$6; shift 6
blender -b --disable-autoexec "$SCENE" -t 2 --python-exit-code 1 --python "$WORK/portrait_compact_control.py" -- --scene-index "$NUM" --face "$PREFIX | FaceFit and folded lid margins" --head "$PREFIX | Cranial vault and cervical support" "$PREFIX | External pinna R" "$PREFIX | External pinna L" "$PREFIX | Bust underside closure" --eye "$PREFIX | Scleral volume R" "$PREFIX | Scleral volume L" "$PREFIX | Iris diaphragm R" "$PREFIX | Iris diaphragm L" "$PREFIX | Pupil baffle R" "$PREFIX | Pupil baffle L" --optical "$PREFIX | Corneal shell R" "$PREFIX | Corneal shell L" --presets "$WORK/freeze-D33-portrait-adaptive64raw.json" --out "$OUT" --expected-sha "$SHA" "$@"
