#!/bin/bash
set -euo pipefail
INPUT=$1; NUM=$2; PREFIX=$3; OUT=$4; SHA=$5; FIXTURE=$6; shift 6
T=$(cd -- "$(dirname -- "$0")/../.." && pwd)
blender -b --disable-autoexec "$INPUT" -t 2 --python-exit-code 1 --python "$T/day-2-10/lighting/portrait_control.py" -- --scene-index "$NUM" --face "$PREFIX | FaceFit and folded lid margins" --head "$PREFIX | Cranial vault and cervical support" "$PREFIX | External pinna R" "$PREFIX | External pinna L" "$PREFIX | Bust underside closure" --eye "$PREFIX | Scleral volume R" "$PREFIX | Scleral volume L" "$PREFIX | Iris diaphragm R" "$PREFIX | Iris diaphragm L" "$PREFIX | Pupil baffle R" "$PREFIX | Pupil baffle L" --optical "$PREFIX | Corneal shell R" "$PREFIX | Corneal shell L" --presets "$FIXTURE" --out "$OUT" --expected-sha "$SHA" "$@"
