# Matched ocular views

DAY-3-2 reuses the exact synthetic tools/day-2-10/lighting/freeze-D210-optics.json
and whole-head freeze-D210-portrait-adaptive32.json fixtures. Do not alter camera,
world, key position, exposure, sampling, or crop between a before/after pair.
The macro fixtures are raw CPU Cycles, 48 samples without a claim of denoising;
the whole-head fixture is adaptive32.

Run the existing wrapper from the repository root with a separately authorized
local native file, its SHA-256, and a new local output directory:

    L=tools/day-2-10/lighting
    D210_PRESET=freeze-D210-optics.json bash "$L/run_portrait.sh" "$INPUT" "$L" "$INDEX" "$PREFIX" "$OUT" "$INPUT_SHA" --takes 01_pos72_window_left 02_neg63_window_left 03_eyes_front_window_left 04_eyes_front_window_right 05_pos72_window_right 06_neg63_window_right
    D210_PRESET=freeze-D210-portrait-adaptive32.json bash "$L/run_portrait.sh" "$INPUT" "$L" "$INDEX" "$PREFIX" "$OUT_HEAD" "$INPUT_SHA" --groom "$PREFIX | Scalp • strand groom" "$PREFIX | Lashes • strand groom" "$PREFIX | Brows • strand groom" --takes 13_head_front_window 14_head_neg35_window 15_head_pos35_window

Use scene 16 / D210 for the accepted working I and scene 18 / D32 for the separate
anterior assembly study. Optical comparisons exclude groom but retain cornea.
Use the same named takes for both sources. Only compare completed actual PNG and
corresponding camera sidecars; an interrupted queued take is not evidence.
Do not confuse identical camera with identical light across a deliberate key swap.
Local PNGs, extracted reference coordinates, native binary and detailed model
witnesses are not Git assets.
