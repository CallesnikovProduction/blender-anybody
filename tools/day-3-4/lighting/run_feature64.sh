#!/bin/bash
set -euo pipefail
SCENE=$1; WORK=$2; NUM=$3; PREFIX=$4; OUT=$5; SHA=$6; shift 6
blender -b --disable-autoexec "$SCENE" -t 2 --python-exit-code 1 --python "$WORK/portrait_control.py" -- --scene-index "$NUM" --face "$PREFIX | FaceFit and folded lid margins" --head "$PREFIX | Cranial vault and cervical support" "$PREFIX | External pinna R" "$PREFIX | External pinna L" "$PREFIX | Bust underside closure" --eye "$PREFIX | Scleral volume R" "$PREFIX | Scleral volume L" "$PREFIX | Iris diaphragm R" "$PREFIX | Iris diaphragm L" "$PREFIX | Pupil baffle R" "$PREFIX | Pupil baffle L" --optical "$PREFIX | Corneal shell R" "$PREFIX | Corneal shell L" --presets "$WORK/freeze-D34-feature64raw.json" --out "$OUT" --expected-sha "$SHA" "$@"
