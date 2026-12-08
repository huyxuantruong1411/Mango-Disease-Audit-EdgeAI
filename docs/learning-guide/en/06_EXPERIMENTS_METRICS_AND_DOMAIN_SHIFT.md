# 06. Experiments, Evaluation Metrics, and Domain Shift

## 1. Evaluation Metrics and Statistical Tests

Because specimen-grouped splits yield uneven fold sizes and multi-class performance cannot be judged by accuracy alone, I report **Accuracy**, **Macro-Precision**, **Macro-Recall**, **Macro-F1** (unweighted class mean), **1,000-resample Bootstrap 95% CIs**, exact two-sided **McNemar** binomial tests on discordant test predictions, and **AURC** (Area Under the Risk–Coverage Curve—lower is better for selective prediction). These utilities live in [`evaluation.py`](../../../src/mango_edge_cv/evaluation.py) and [`models.py`](../../../src/mango_edge_cv/models.py).

<!-- BEGIN illustration F15 -->
![Four toy examples of metrics and statistical tests.](../assets/en/F15_metrics_and_tests_primer.png)

*Figure 15. Accuracy/Precision/Recall/Macro-F1, bootstrap CI, McNemar and AURC — one toy example each (teaching numbers).*
<!-- END illustration F15 -->

## 2. Canonical Leaf Pose Normalization Before External Testing

Studio images in `MangoLeafBD` are relatively upright, whereas external `MLDID` field images (`512×512`) show diagonal, vertical, or inverted leaves. Before external feature extraction, `canonicalize_leaf_organ_image` ([`preprocessing.py`](../../../src/mango_edge_cv/preprocessing.py)) computes the spatial covariance of foreground mask coordinates `(x, y) ∈ M_fg`, extracts the principal eigenvector orientation `θ`, rotates the image by `-θ` so the midrib aligns horizontally, crops tightly with a `6%` margin onto neutral gray `[232, 232, 232]`, and stretches foreground luminance `[P5, P95] → [18, 238]`.

**Practical caveat:** A PCA eigenvector defines an orientation axis without a unique sign, so the normalized leaf tip may end up pointing **left or right** (180° ambiguity). Because 5-Patch and MGCT depend on left/right layout, this 180° flip should be kept in mind when analyzing `MLDID` transfer.

<!-- BEGIN illustration F16 -->
![Leaf at three angles, principal axis, normalised result and the 7 algorithm steps.](../assets/en/F16_canonical_pose_pca.png)

*Figure 16. PCA on the leaf’s pixel coordinates → rotate the long axis to horizontal; note a PCA axis has no direction, so the tip can end up left or right.*
<!-- END illustration F16 -->

## 3. From Studio to Field: External Cross-Dataset Validation on `MLDID` (`Table 7`)

`Table 7` evaluates only the **5 shared classes** (`Anthracnose`, `Bacterial_Canker`, `Die_Back`, `Gall_Midge`, `Healthy`, where random chance is `20%`; this is a 5-class experiment, separate from the 8-class results in `Table 3`/`Table 4`):

- **In-domain 5-class (`MangoLeafBD`, `N = 455`):** `99.34%` (source view) and `96.04%` (Canonical Pose, `v5_locked`).
- **External `MLDID` (`N = 3,000`, zero-shot unaligned):** `31.27%` Accuracy (`0.2886` Macro-F1).
- **External `MLDID` (`N = 3,000`, zero-shot + Canonical Pose):** jumps to `42.63%` Accuracy (`0.4395` Macro-F1, `+11.36%` gain). This is **zero-shot cross-dataset evaluation** (zero target-domain images or labels seen during training).
- **External `MLDID` + Block-CORAL (`31.43%`):** CORAL is **transductive unsupervised domain adaptation** (it uses unlabeled target features from `MLDID` to match quantiles and block covariances), **not** zero-shot, and here drops accuracy from `42.63%` to `31.43%` because field clutter violates global linear covariance alignment.

<!-- BEGIN illustration F17 -->
![Table 7 chart with the chance level, a protocol-naming table and CORAL intuition.](../assets/en/F17_domain_shift_coral.png)

*Figure 17. In-domain ≈ 99% but MLDID only ≈ 31–43% (chance = 20%); CORAL is unsupervised transductive adaptation, not zero-shot.*
<!-- replaces ../assets/en/06_domain_shift.svg (keep or remove the old reference) -->
<!-- END illustration F17 -->

## 4. Edge-AI Trade-Offs: Single-Core CPU Latency and Footprint (`Table 6`, `v5_locked`)

In `Table 6` (single-core CPU benchmark with `OMP_NUM_THREADS=1`), under the repository's canonical **`v5_locked`** snapshot:
- **Stage 1 (`M10`):** `21.58 ms` (`46.3 FPS`), model file `0.47 MB` (`480.2 KB`), process RAM `1,859 MB` RSS.
- **Two-Stage Gated (`τ = 0.65`):** `21.74 ms` (`46.0 FPS`), model file `4.08 MB`.
- **CNN baselines:** `MobileNetV3-Small` (`48.70 ms`, `9.80 MB`), `MobileNetV2` (`56.42 ms`, `13.60 MB`), `ResNet50` (`272.04 ms`, `97.80 MB`).

**Two essential distinctions to keep clear when reading this table:**
1. Always separate **on-disk model file size** (`480.2 KB` / `4.08 MB`) from **process runtime memory** (~`1.86 GB` RSS from Python/OpenCV/scikit-learn); `480.2 KB` is never RAM usage.
2. I lock `v5_locked` as the official snapshot throughout this repository, while transparently documenting the archived `v8_rerun` CSVs (where `MobileNetV3-Small` measures `16.69 ms`, faster than the proposed `27.66 ms`) in [`../../KNOWN_ISSUES.md`](../../KNOWN_ISSUES.md).

<!-- BEGIN illustration F18 -->
![Comparison table with inline bars and a note on file size versus RAM.](../assets/en/F18_edge_tradeoff_table.png)

*Figure 18. Latency, file size, in-domain and MLDID accuracy of the proposed pipeline versus three CNNs; 'model file' kept distinct from 'process RAM'.*
<!-- END illustration F18 -->

## 5. Evidence Map Across Tables 1–7

The summary below connects each CSV table in [`results/tables/`](../../../results/tables/) to what it actually supports—and what it does not prove—to prevent overclaiming.

<!-- BEGIN illustration F19 -->
![Seven-row table linking question, key result, what it supports and its limit.](../assets/en/F19_evidence_map_tables.png)

*Figure 19. What each results table supports and what it does not show.*
<!-- END illustration F19 -->
