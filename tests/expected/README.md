# Expected Ground-Truth Verdicts (M0 Visual Review)

Recorded by visual inspection of all 5 real images against `FG_00.png` and `Mask_00_00.bmp` before any pipeline execution.

## Root Case (`AI_sample_CAD/`)

1. **`BG_00.png` (Negative Control)**
   - **Scene:** Grey painted metal box sitting on a black/white block over a patterned bedspread; all fitted hardware present.
   - **Expected:** 0 `ABSENT` among `VISIBLE` parts; >= 85% of `VISIBLE` parts `PRESENT`.
   - **Key visible parts (`PRESENT`):** `box` (2), `large_washer_1..5` (6–10), `hex nut ...017..021` (22–26), `hex nut ...003` (27), `M8_nuts_3` (16), `hex nut ...028` (32).
   - **CAD-absent (`NOT_VISIBLE_IN_CAD`):** IDs 29, 30, 31 (plus any IDs classified as `SPECKLE` by S1).

2. **`BG_00_TestImage.png`**
   - **Visual diff vs `BG_00.png`:** Top-right front fastener (`id=10 large_washer_1` + `id=24 hex nut style 1 gradeab_iso-7_BRep_1.021`) has been retouched out with a smooth grey patch.
   - **Expected:** `id=10` and `id=24` → `ABSENT`; remaining 4 front fasteners (`id=6, 7, 8, 9, 22, 23, 25, 26`) and `box` (`id=2`) → `PRESENT`.

3. **`BG_00_TestImage2.png`**
   - **Visual diff vs `BG_00.png`:** Top-right front fastener (`id=10` + `id=24`) is present, slightly offset/re-composited with a faint boundary halo (304 pixels with `alpha < 255` in `[2628..2975, 840..1187]`).
   - **Expected:** Top-right fastener (`id=10`, `id=24`) → `PRESENT` (or `UNCERTAIN` if offset exceeds refinement radius, though visually the bolt+washer is fitted); remaining 4 front fasteners (`id=6, 7, 8, 9, 22, 23, 25, 26`) and `box` (`id=2`) → `PRESENT`.

4. **`BG_00_TestImage3.png`**
   - **Visual diff vs `BG_00.png`:** Top-left front fastener (`id=7 large_washer_4` + `id=25 hex nut style 1 gradeab_iso-7_BRep_1.017`) is replaced/corrupted by a scribbled grey circular texture (hex bolt head missing/obliterated).
   - **Expected:** `id=25` (and `id=7`) → `ABSENT` (or `UNCERTAIN` for washer rim); remaining 4 front fasteners (`id=6, 8, 9, 10, 22, 23, 24, 26`) and `box` (`id=2`) → `PRESENT`.

## `TestCase2` (`AI_sample_CAD/TestCase2/`)

5. **`TestCase2/BG_00.png`**
   - **Scene:** Near-frontal grey metal box on a red/yellow floral cushion with wall/outlet behind and laptop on right.
   - **Visual diff vs `TestCase2/FG_00.png`:** On the center plate (`id=2 Side cover-1`), the top-left and top-right bolt holes are empty; the bottom-left and bottom-right bolts are fitted. Left-edge upper bolt (`id=19 Bolts_M10_1`) and lower bolt (`id=15 Bolts_M10_5`) are visible.
   - **Expected:**
     - `id=30` (`Bolts_M8_2`, top-left plate) → `ABSENT`
     - `id=31` (`Bolts_M8_1`, top-right plate) → `ABSENT`
     - `id=28` (`Bolts_M8_4`, bottom-left plate) → `PRESENT`
     - `id=29` (`Bolts_M8_3`, bottom-right plate) → `PRESENT`
     - `id=2` (`Side cover-1`), `id=32` (`Box`), `id=19` (`Bolts_M10_1`) → `PRESENT`
     - 10 CAD-absent IDs (`1, 3, 6, 10, 12, 13, 18, 20, 26, 27`) → `NOT_VISIBLE_IN_CAD`
