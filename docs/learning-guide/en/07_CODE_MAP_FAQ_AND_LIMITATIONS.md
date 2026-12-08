# 07. Code Map, Frequently Asked Questions, and System Limitations

## 1. Mapping Concepts to Code Modules and Notebook Sections

According to [`notebooks/README.md`](../../../notebooks/README.md), [`notebooks/Agri_EdgeAI_Mango_Research_fixed_v5.ipynb`](../../../notebooks/Agri_EdgeAI_Mango_Research_fixed_v5.ipynb) is the canonical executed research notebook, while [`src/mango_edge_cv/`](../../../src/mango_edge_cv/) is the supporting modular Python package I extracted for reuse and testing:

| Stage / Concept | Module & Key Symbols (`src/mango_edge_cv/`) | `v5` Notebook Section | Output Tables / Artifacts |
|---|---|---|---|
| Constants & Seed | [`config.py`](../../../src/mango_edge_cv/config.py) (`FEATURE_BRANCH_DIMS`, `SEED = 20261022`) | Sections 1–3 | [`configs/mango_v5_default.yaml`](../../../configs/mango_v5_default.yaml) |
| Specimen Audit & 5-View Shortcut | [`audit.py`](../../../src/mango_edge_cv/audit.py) (`build_audited_manifest`, `run_background_shortcut_audit`) | Sections 4–6 | `Table 1`, `Table 2`, [`manifest_MANGO_audited.csv`](../../../results/manifests/manifest_MANGO_audited.csv) |
| ROI Segmentation, 3 Quality Gates, Canonical Pose | [`preprocessing.py`](../../../src/mango_edge_cv/preprocessing.py) (`segment_plant_organ_roi`, `apply_adaptive_quality_preprocessing`, `canonicalize_leaf_organ_image`) | Sections 7–8 | `Fig05`, `Fig06`, `Fig14` |
| 7 Feature Branches (`2,003` D) & Shared Sobel | [`features.py`](../../../src/mango_edge_cv/features.py) (`extract_fast_all_branches`, `compute_hog_128`) | Section 9 | `Fig07`, `Fig07b` |
| Block-PCA, Temperature Scaling, Two-Stage Gate, CORAL | [`models.py`](../../../src/mango_edge_cv/models.py) (`BlockPCACompressor`, `CalibratedConfidenceGatedSystem`, `coral_align_features`) | Sections 10–11 | `Table 3`, `Table 4`, [`results/models/*.joblib`](../../../results/models/) |
| Ablation, Robustness, CPU Benchmark, MLDID | [`evaluation.py`](../../../src/mango_edge_cv/evaluation.py) (`bootstrap_macro_f1_ci`, `mcnemar_exact_pvalue`) | Sections 12–14 | `Table 5`, `Table 6`, `Table 7` |
| Plotting & EDA | [`visualization.py`](../../../src/mango_edge_cv/visualization.py), [`eda.py`](../../../src/mango_edge_cv/eda.py) | Sections 15–17 | [`results/figures/`](../../../results/figures/), [`results/eda/`](../../../results/eda/) |

<!-- BEGIN illustration F20 -->
![Module table, data flow and a common question lookup.](../assets/en/F20_code_map_modules.png)

*Figure 20. Module → function → notebook v5 section → figure/table, plus a common question → file lookup.*
<!-- END illustration F20 -->

## 2. Caveats for Supporting Scripts in `scripts/`

- [`scripts/verify_locked_results.py`](../../../scripts/verify_locked_results.py): runs `57` selected-value consistency checks against [`results/tables/Table1..7.csv`](../../../results/tables/) and [`manifest_MANGO_audited.csv`](../../../results/manifests/manifest_MANGO_audited.csv); it is **not** a full re-execution from raw images.
- [`scripts/predict_single_image.py`](../../../scripts/predict_single_image.py): if loading a serialized `.joblib` artifact fails, it fits a synthetic Gaussian demo fallback—never use that fallback output as a real disease classification demonstration. Also, `--canonical-pose` rotates the input image before querying the standard source-view artifact, which is not the separately trained canonical-pose classifier evaluated in `Table 7`.
- [`scripts/run_full_pipeline.py`](../../../scripts/run_full_pipeline.py): in the raw-image branch (`--mango-root`), `build_audited_manifest` is called with `MANGO_MAIN_CLASSES` in the `track_name` argument and its return value is treated as a DataFrame (whereas `audit.py` returns a 3-tuple `(df, class_names, audit_df)`), and `--mldid-root` is parsed without a downstream execution block. See [`../../KNOWN_ISSUES.md`](../../KNOWN_ISSUES.md).

## 3. Frequently Asked Questions (FAQ)

1. **Why did I choose handcrafted features + classical ML instead of an end-to-end CNN?**
   My goal is step-by-step auditability (leakage auditing, conditional quality gates, explicit feature-block attribution) alongside a `480.2 KB` Stage-1 model file. Note that the CPU latency advantage over `MobileNetV3-Small` holds in `v5_locked` (`21.58 ms` vs. `48.70 ms`) but reverses in the archived `v8_rerun` (`27.66 ms` vs. `16.69 ms`).
2. **Why does accuracy drop from `98.47%` in-domain to `42.63%` on `MLDID`?**
   `MangoLeafBD` has uniform studio backgrounds and class-correlated resolutions (`Table 2`, README §8). Field photos in `MLDID` (5 shared classes) introduce unconstrained backgrounds, lighting, and leaf poses; Canonical Pose recovers `+11.36%` (`31.27% → 42.63%`, `Table 7`), showing cross-domain generalization remains an open challenge.
3. **What happens if a non-leaf photo passes through the confidence gate?**
   The classifier still assigns one of the 8 known classes; the confidence gate routes between Stage 1 and Stage 2 and does **not** perform open-set rejection.

## 4. Documented Discrepancies and Limitations

- See [`../../KNOWN_ISSUES.md`](../../KNOWN_ISSUES.md) for the complete list of snapshot notes (`v5_locked` vs. `v8_rerun`), reconciled prose/figure items (`Fig02`, `Fig08`, `Fig10`, manifest split counts), and code behaviors to verify on real images.
