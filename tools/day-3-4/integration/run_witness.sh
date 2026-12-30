#!/bin/bash
set -euo pipefail
F=$1; R=$2; O=$3; SHA=$(sha256sum "$F" | awk '{print $1}')
blender -b --disable-autoexec "$F" -t 1 --python-exit-code 1 --python "$R/tools/day-2-7/portrait_guard.py" -- "$O.json"
blender -b --disable-autoexec "$F" -t 1 --python-exit-code 1 --python "$R/tools/day-2-5/groom_signature.py" -- "$O-groom.json"
blender -b --disable-autoexec "$F" -t 1 --python-exit-code 1 --python "$R/tools/day-3-3/integration/d33_native_contract.py" -- --expected-sha "$SHA" --out "$O-contract.json" --scenes 19 20
