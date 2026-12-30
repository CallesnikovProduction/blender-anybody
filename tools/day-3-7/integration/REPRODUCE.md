# DAY-3-7 · Local nasal geometry study (not selected)

Working scene stays **22**, N1=1/purse=0. Scene 23 is an isolated native
experiment. Source is the exact verified, unmerged DAY-3-6 archive,
22 historical scenes. No merge or private input committed.

## Tested methods
1. Existing-connectivity inset N1: actual separated shallow concave
   relief with reversible native key. Mechanical checks passed.
   Full and half strength retain angular triangular edges under low
   camera; neither is selected.
2. Local T0: linear conforming midpoint subdivision within the two
   internal vestibular disks. Old 1851 vertex entries and all previous
   native key arrays remain exact; explicit new point weights and
   parent triangles; no root-host remap. T0 changes actual interpolated
   shading normals even at identical piecewise physical surface.
3. P2: analytic boundary-zero slope inward field sampled on T0 native
   children. Actual physical recess, lower local strain than N1; still
   an artificial inner plate under both low-front views. Not promoted.
   Key zero returns T0 (not exact S22 appearance); key one is P2.

## Replay
Supply explicit authorized private model-only source NPZ and private
component configuration. apply_local_t0 takes c with the two
native core lists and the frozen actual edge_order; it checks the
undirected graph and exact ordered edge replay. apply_bowl takes mp
(the exact local map), c (private field parameters), source (source
NPZ path or explicit native arrays) and selected: 1. apply_tissue
takes the declared nose_key, exact world delta, child weights and
parent array. Use the same frozen order in both editions, no guessed
edge permutation or topology matching. The 34 new point weights and
ordered rows must match natively. All these replay inputs remain private.

    T=tools/day-3-7
    blender -b --disable-autoexec --factory-startup -t 2 --python-exit-code 1 \
     --python "$T/integration/assemble_D37.py" -- "$SOURCE" "$RAW" \
     --expected-sha "$SOURCE_SHA" \
     --component "$T/anatomy/local_topology.py:apply_local_t0" \
     --component "$T/anatomy/bowl_geometry.py:apply_bowl" \
     --component "$T/surface/surface_d37.py:apply_tissue" \
     --config "$PRIVATE_COMPONENT_CONFIG" --report "$PRIVATE_REPORT"
    blender -b --disable-autoexec "$RAW" -t 1 --python-exit-code 1 \
     --python "$T/integration/mark_D37_experiment.py" -- \
     --expected-sha "$RAW_SHA" --out "$MARKED_RAW"
    python tools/day-2-10/integration/scrub_D210_ui.py "$MARKED_RAW" "$FINAL" \
     --max-bytes 300000000

Cold witness verification uses portrait_guard.py, groom_signature.py,
d33_native_contract.py --scenes 22 23, and d37_release_qa.py
with sole authorized FaceFit geometry and five independently copied skin
material roles. Compare all 22 archival scenes exact and actual new S23
native arrays across editions. Model-only fixed cameras include low
frontal two opposing light setups and both low obliques. Do not equate
successful physical recess measurements, or darker apertures, with
natural anatomy or personal likeness.

No public photos, videos, source-specific maps, private numerical
configurations, or native archives. All final reference comparison and
source evidence transmitted only privately to authorized owner.
