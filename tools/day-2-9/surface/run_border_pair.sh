#!/bin/bash
set -euo pipefail
[[ $# -ge 5 ]] || { echo 'INPUT SHA SCENE_NUM PREFIX OUT --takes IDs...'; exit 2; }
P="$(cd -- "$(dirname -- "$0")" && pwd)"
W="$(dirname "$P")/lighting"
INPUT=$1;SHA=$2;NUM=$3;PREFIX=$4;OUT=$5;shift 5
[[ $(sha256sum "$W/freeze-D29.json" |cut -d' ' -f1) = 2fcc80e2059590f437437d612647bd198b6eb889e91761744e082c567ef6b440 ]]
blender -b --disable-autoexec "$INPUT" -t 2 --python-exit-code 1 --python "$P/portrait_eye_border.py" -- --scene-index "$NUM" --face "$PREFIX | FaceFit and folded lid margins" --head "$PREFIX | Cranial vault and cervical support" --eye "$PREFIX | Scleral volume R" "$PREFIX | Scleral volume L" "$PREFIX | Iris diaphragm R" "$PREFIX | Iris diaphragm L" "$PREFIX | Pupil baffle R" "$PREFIX | Pupil baffle L" --optical "$PREFIX | Corneal shell R" "$PREFIX | Corneal shell L" --presets "$W/freeze-D29.json" --out "$OUT" --expected-sha "$SHA" "$@"
