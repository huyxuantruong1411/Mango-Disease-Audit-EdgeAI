# 03. Image Preprocessing and Three Quality Gates

## 1. Input Standardization and Heuristic Leaf Segmentation

Before measuring image quality or extracting features, I center-crop each RGB frame (`r = 0.88`) and resize it to `256×256` (`read_and_standardize_rgb` in [`preprocessing.py`](../../../src/mango_edge_cv/preprocessing.py)).

`segment_plant_organ_roi` isolates the leaf using a **color-and-morphology heuristic** (not a trained neural segmentation network):

1. Compute CIE-LAB chromaticity `C* = sqrt((a* − 128)² + (b* − 128)²)`.
2. Form the hybrid salience map `S_roi = clip(0.60·S + 1.25·C*, 0, 255)`, preserving both saturated green tissue and brown/yellow necrotic lesions.
3. Apply Otsu thresholding on `S_roi`, suppress studio background pixels (`(V > 230 & S < 28)` or `V < 15`), and clear a `3%` border margin.
4. Refine with a `7×7` elliptical kernel: morphological closing (2 iterations) followed by opening (1 iteration).
5. Keep the largest 8-connected component if its area lies within `[4%, 92%]` of the frame (falling back to a centered ellipse otherwise).

<!-- BEGIN illustration F06 -->
![Intermediate maps of the leaf-segmentation algorithm and a 9×9 morphology illustration.](../assets/en/F06_roi_segmentation_steps.png)

*Figure 6. Salience 0.60·S + 1.25·Chroma → Otsu threshold → studio-background removal → closing/opening → largest connected component.*
<!-- END illustration F06 -->

## 2. Three Conditional Quality Gates (`apply_adaptive_quality_preprocessing`)

Applying smoothing or contrast enhancement unconditionally degrades clean leaf venation and amplifies sensor noise (`Table 5`: unconditional CLAHE at noise `σ = 10` drops Macro-F1 to `0.4207`, worse than raw features at `0.5114`). Therefore, I evaluate three metrics strictly inside the foreground mask and trigger repair only when thresholds are crossed:

1. **Gate 1 — Donoho–Johnstone MAD Noise Estimator:**
   - Compute high-frequency residuals `R = I_gray − MedianBlur_3×3(I_gray)` inside the foreground mask and estimate `σ̂_MAD = median(|R − median(R)|) / 0.6745`.
   - `σ̂_MAD ≥ 10.0`: cascaded `MedianBlur 3×3` + `GaussianBlur (σ = 0.65)`.
   - `5.5 ≤ σ̂_MAD < 10.0`: mild `GaussianBlur 3×3 (σ = 0.55)`.
   - `σ̂_MAD < 5.5`: bypass smoothing completely.
   - *(Note: on white Gaussian noise, `σ̂_MAD` from a `3×3` median residual reads ~`0.59 × σ`, so do not equate `σ̂` thresholds directly with injected `σ` in `Table 5`.)*
2. **Gate 2 — Central-Window Specular Glare Attenuation (`72%` central box):**
   - Detect `V > 238 & S < 38` inside `valid_mask`. If the glare fraction lies in `[0.003, 0.22]`, dilate the mask (`5×5` ellipse) and fill using `GaussianBlur 11×11 (σ = 2.5)`.
   - *(Implementation caveat noted in [`PROVENANCE_AND_DISCREPANCIES.md`](../illustration_sources/docs/PROVENANCE_AND_DISCREPANCIES.md): `_usable_foreground_mask` excludes `V > 222 & S < 30`, so only highlights with `30 ≤ S < 38` are counted inside `valid_mask`; hit-rates on real dataset images should be checked before claiming general flash-glare removal.)*
3. **Gate 3 — Foreground `L*` Contrast Stretch and Mild CLAHE:**
   - On non-glare foreground pixels, if `std(L*) < 38.0` or `P95 − P5 < 132.0`, linearly stretch `[P2, P98] → [12, 242]` and apply mild CLAHE (`clipLimit = 1.55`, `8×8` tiles) strictly inside the foreground leaf mask.

In `Table 5`, my quality-gated preprocessing achieves `0.8647` Macro-F1 at `σ = 10` (`+0.3533` over raw `0.5114`) and `0.8012` under `-40%` low-light dimming.

<!-- BEGIN illustration F07 -->
![Three quality gates with worked numbers, real code outputs and the Table 5 chart.](../assets/en/F07_quality_gates_three.png)

*Figure 7. Noise (MAD, thresholds 5.5/10), glare (V>238 & S<38, 0.3–22%), contrast (std L*<38 or P95−P5<132) — check first, process later.*
<!-- replaces ../assets/en/03_quality_gates.svg (keep or remove the old reference) -->
<!-- END illustration F07 -->
