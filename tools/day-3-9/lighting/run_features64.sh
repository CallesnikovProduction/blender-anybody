#!/bin/bash
set -euo pipefail
F=$1; N=$2; P=$3; O=$4; S=$5; shift 5
T=$(cd -- "$(dirname -- "$0")/../.." && pwd)
blender -b --disable-autoexec "$F" -t 2 --python-exit-code 1 --python "$T/day-2-10/lighting/portrait_control.py" -- --scene-index "$N" --face "$P | FaceFit and folded lid margins" --head "$P | Cranial vault and cervical support" "$P | External pinna R" "$P | External pinna L" "$P | Bust underside closure" --eye "$P | Scleral volume R" "$P | Scleral volume L" "$P | Iris diaphragm R" "$P | Iris diaphragm L" "$P | Pupil baffle R" "$P | Pupil baffle L" --optical "$P | Corneal shell R" "$P | Corneal shell L" --groom "$P | Lashes • strand groom" "$P | Brows • strand groom" --presets "$T/day-3-4/lighting/freeze-D34-feature64raw.json" --out "$O" --expected-sha "$S" --takes "$@"
