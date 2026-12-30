#!/bin/bash
set -euo pipefail
IN=$1; P=$2; W=$3; OUT=$4; SHA=$5; shift 5
blender -b --disable-autoexec "$IN" -t 2 --python-exit-code 1 --python "$W/portrait_compact_control.py" -- --scene-index 19 --face "D33 | FaceFit and folded lid margins" --head "D33 | Cranial vault and cervical support" "D33 | External pinna R" "D33 | External pinna L" "D33 | Bust underside closure" --eye "D33 | Scleral volume R" "D33 | Scleral volume L" "D33 | Iris diaphragm R" "D33 | Iris diaphragm L" "D33 | Pupil baffle R" "D33 | Pupil baffle L" --optical "D33 | Corneal shell R" "D33 | Corneal shell L" --presets "$P/freeze-D33-skin.json" --out "$OUT" --expected-sha "$SHA" "$@"
