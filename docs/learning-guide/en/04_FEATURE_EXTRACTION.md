# 04. Seven-Branch Handcrafted Feature Extraction (`2,003` D)

## 1. Overview of the Shared-Sobel Seven-Branch Engine

After preprocessing, the `256×256` frame is downsampled to a unified `128×128` grid in `extract_fast_all_branches` ([`features.py`](../../../src/mango_edge_cv/features.py)). Rather than recomputing derivatives multiple times, I run a **single `3×3` Sobel pass** to produce `G_x`, `G_y`, gradient magnitude `M`, and orientation `Θ`, which are shared across gradient-dependent branches.

The raw vector has `2,003` dimensions split into two distinct blocks:
- **Color–texture–quality block (`239` D):** HSV (`52`) + CIE-LAB (`57`) + LBP (`28`) + 5-Patch (`45`) + quality vector `q` (`7`) + MGCT (`50`).
- **Spatial gradient HOG block (`1,764` D):** accounts for `88.1%` of all raw dimensions (`1,764 / 2,003`).

<!-- BEGIN illustration F08 -->
![Table of the seven branches with small visuals and a proportion bar for 2,003 dimensions.](../assets/en/F08_seven_branches_ledger.png)

*Figure 8. Dimension ledger: 52+57+28+45+7+50 = 239; plus HOG 1,764 = 2,003.*
<!-- replaces ../assets/en/04_feature_dimensions.svg (keep or remove the old reference) -->
<!-- END illustration F08 -->

## 2. Branch 3 — LBP (`28` D): Reading Surface Texture

Local Binary Patterns (LBP) capture surface roughness, fungal specks, or powdery coatings by comparing each center pixel against its 8 neighbors to form an 8-bit code (`0..255`).

To keep dimensionality compact and rotation-invariant, I use a precomputed 256-entry lookup table (`_LBP_RIU2_LUT`) in `features.py` mapping rotation-invariant uniform patterns (`riu2`, at most 2 bit transitions) into bins `0..8` and all non-uniform codes into bin `9` (`10` bins total). Evaluated at radii `R = 1` (`10` D) and `R = 2` (`10` D), plus `8` local sub-patch entropy values, this yields `10 + 10 + 8 = 28` dimensions.

<!-- BEGIN illustration F09 -->
![LBP worked example on a 3×3 patch, a real LBP map and the 28-dimension composition.](../assets/en/F09_lbp_texture_walkthrough.png)

*Figure 9. 3×3 patch → 8-bit code → riu2 reduction to 10 bins → 28-dimensional histogram (10+10+8).*
<!-- END illustration F09 -->

## 3. Branch 4 — Shared-Sobel HOG (`1,764` D): Describing Edge Directions

In `compute_hog_128` ([`features.py`](../../../src/mango_edge_cv/features.py)), using the shared Sobel magnitude and orientation maps on the `128×128` grid, I compute:

1. Partition the image into an `8×8` grid of `16×16`-pixel cells.
2. Within each cell, each pixel votes its gradient magnitude via bilinear interpolation into `9` orientation bins over `[0°, 180°)`.
3. Group `2×2` cells into overlapping blocks (`7×7 = 49` blocks, `36` values per block).
4. Apply L2-Hys normalization per block (L2 normalize, clip at `0.2`, and re-normalize) for illumination invariance.
5. Flatten to `49 × 36 = 1,764` dimensions. *(Note: `features.py` implements `8×8` cells of `16×16` px and `9` orientation bins; `README.md` §4.1 has been aligned accordingly.)*

<!-- BEGIN illustration F10 -->
![HOG steps with a 3×3 Sobel example, real orientation sticks per cell and an L2-Hys example.](../assets/en/F10_hog_edges_walkthrough.png)

*Figure 10. Sobel → 9-orientation voting → 16×16 cells → 2×2 blocks (49 blocks × 36 = 1,764) → L2-Hys.*
<!-- END illustration F10 -->

## 4. Spatial, Chromatic-Texture, and Quality Branches (`HSV`, `LAB`, `5-Patch`, `MGCT`, `q`)

- **HSV (`52` D):** 16-bin histograms for `H, S, V` (`48`) + `mean(H, S)` (`2`) + `std(S, V)` (`2`) = `52` D.
- **CIE-LAB (`57` D):** 16-bin histograms for `L*, a*, b*` (`48`) + mean, standard deviation, and skewness across all 3 channels (`9`) = `57` D.
- **5-Patch (`45` D):** Evaluates `RGB` moments across 5 spatial regions (`5 × 9 = 45` D) to retain spatial lesion layout.
- **MGCT (`50` D):** Multi-Grid Chromatic-Texture descriptors over 5 regions (`5 × 10 = 50` D), combining color statistics, local entropy, and gradient dispersion.
- **Quality Vector `q` (`7` D):** Summarizes physical frame quality (`σ̂_MAD`, `r_glare`, `mean(L*)`, `std(L*)`, `P95−P5(L*)`, `Var(Laplacian)`, Shannon entropy).

<!-- BEGIN illustration F11 -->
![5-Patch and MGCT regions on the 128×128 image and a table of the seven quality values.](../assets/en/F11_spatial_quality_features.png)

*Figure 11. 5-Patch (5×9 = 45 D), MGCT (5×10 = 50 D), quality vector q (7 D) and how HSV/LAB reach their dimensions.*
<!-- END illustration F11 -->
