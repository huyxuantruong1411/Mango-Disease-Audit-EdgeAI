# Known Issues, Snapshot Provenance, and Discrepancy Log

This document records result-snapshot decisions, prose/figure inconsistencies, flagged existing figures, and implementation behaviors observed while integrating the bilingual illustration pack ([`docs/learning-guide/`](learning-guide/README.md)). **No research numbers, source code (`src/`, `scripts/`), notebooks, or existing publication figures (`results/figures/Fig01…Fig16`, `Figure1…7`) were altered.**

---

## 1. Result Snapshot Decision Required (`v5_locked` vs. `v8_rerun`)

Two table snapshots exist in [`learning-guide/illustration_sources/data/`](learning-guide/illustration_sources/data/):

- **`v5_locked` (current default):** Byte-identical to [`results/tables/Table1..8.csv`](../results/tables/), matching [`README.md`](../README.md), [`docs/EXPERIMENTAL_RESULTS_V5.md`](EXPERIMENTAL_RESULTS_V5.md), [`scripts/verify_locked_results.py`](../scripts/verify_locked_results.py), and existing `Fig01–Fig16`.
- **`v8_rerun`:** Supplied re-run CSVs (`Table1..7`) aligned with outputs in [`notebooks/Agri_EdgeAI_Mango_Research_fixed_v8_eda.ipynb`](../notebooks/Agri_EdgeAI_Mango_Research_fixed_v8_eda.ipynb). Tables 1, 2, and 5 are identical; Tables 3, 4, 6, and 7 differ in **92 cells** (full diff: [`SNAPSHOT_DIFF.csv`](learning-guide/illustration_sources/docs/SNAPSHOT_DIFF.csv)).

The three most visible differences that affect paper/defense claims:

| Item | `v5_locked` (Default) | `v8_rerun` | Impact |
|---|---|---|---|
| **Table 6 — Latency ranking** (Proposed Stage-1 vs. MobileNetV3-Small) | **21.58 ms** vs. 48.70 ms | 27.66 ms vs. **16.69 ms** | "Proposed pipeline is faster than CNN baselines" holds in `v5_locked` but reverses in `v8_rerun`. |
| **Table 7 — Canonical-pose accuracy** (in-domain / MLDID zero-shot) | 96.04% / **42.63%** | **97.36%** / 41.17% | Lower external zero-shot accuracy and higher in-domain canonical-pose accuracy in `v8_rerun`. |
| **Table 6 — ResNet50 external MLDID zero-shot accuracy** | **63.97%** | 52.40% | Proposed rows' external columns in `Table 6` are filled in `v5_locked` and empty (`NaN`) in `v8_rerun`. |

Alternative renders for all 10 snapshot-dependent figures (`F01`, `F02`, `F04`, `F07`, `F12`, `F13`, `F14`, `F17`, `F18`, `F19`) are stored in [`learning-guide/illustration_sources/figures_alt_v8_rerun/`](learning-guide/illustration_sources/figures_alt_v8_rerun/). Owner confirmation is required before switching the default snapshot.

---

## 2. Repository Inconsistencies (Verify Before Reconciling)

From [`PROVENANCE_AND_DISCREPANCIES.md`](learning-guide/illustration_sources/docs/PROVENANCE_AND_DISCREPANCIES.md) (§B):

| ID | Observation | Evidence | Proposed Action (Needs Owner Approval) |
|---|---|---|---|
| **B1** | **Split sizes mismatch.** `README.md` (`Table 1` summary), `EXPERIMENTAL_RESULTS_V5.md`, and `Table 6` caption state **2,795 / 595 / 610** (train/val/test) and `N = 610` held-out test frames. [`manifest_MANGO_audited.csv`](../results/manifests/manifest_MANGO_audited.csv) has **Train_Orig 1,949 / Val_Orig 1,334 / Test_Orig 717** (fold sizes `717 / 1,334 / 667 / 555 / 727`), and reported accuracies (`706/717 = 98.47%`, `702/717 = 97.91%`) are exact multiples of `1/717`. | [`manifest_MANGO_audited.csv`](../results/manifests/manifest_MANGO_audited.csv), [`audit.py`](../src/mango_edge_cv/audit.py) | Check printed counts in the canonical `v5` notebook and reconcile prose only after owner sign-off. (`F05` displays the manifest fold sizes `717/1,334/667/555/727`.) |
| **B2** | **`Fig02` text vs. `audit.py`.** `Fig02` text states the pHash median threshold is computed over "63 AC coefficients". [`audit.py`](../src/mango_edge_cv/audit.py) line 36 computes `np.median(dct_mat[1:, 1:])` over **49** coefficients (excluding row 0 and column 0) and then thresholds all 64 coefficients. | `audit.py` L36–37, `Fig02` | Verify in notebook §6; update string in `scripts/render_publication_diagrams.py` if approved. |
| **B3** | **`Fig10` hyper-parameters vs. code/notebook.** `Fig10` lists `LR C=0.35`, `SVM C=4.0 γ=scale`, `MLP α=1e-3`, `cosine-kNN k=11`. [`models.py`](../src/mango_edge_cv/models.py) L160–210 and the `v5` notebook use validation-selected `LR C`, `SVC(C=3.0, kernel='rbf', class_weight='balanced')`, `MLP(hidden_layer_sizes=(128,), alpha=0.5)`, and `kNN(n_neighbors=7, weights='distance', metric='cosine')`. | `models.py` L160–210, `Fig10`, `README.md` §5.1 | Verify and update `Fig10` text (and matching `README.md` §5.1 lines) only with owner approval. |
| **B4** | **`Fig10` title wording.** Uses "Selective Risk **Guarantee**", which conflicts with the terminology policy (the confidence gate is a routing rule, not a correctness guarantee). | `Fig10`, [`learning-guide/README.md`](learning-guide/README.md) | Propose renaming to "Selective-Risk Trade-off" in `scripts/render_publication_diagrams.py`. |
| **B5** | **Macro-F1 of `M10`.** `Fig08` and `Fig10` print `0.9780`, whereas `Table 3` and `Table 4` report **0.9789**. | `Fig08`, `Fig10`, `Table3`, `Table4` | Verify and align figure labels if approved. |
| **B6** | **Legacy SVG domain-shift chart (`make_diagrams.py`).** Omitted the `20%` chance baseline and the fact that `Table 7` is a **5-class** experiment (not the 8-class setup). | [`learning-guide/make_diagrams.py`](learning-guide/make_diagrams.py) | Superseded in chapters by `F17`. |
| **B7** | **`Fig01` and `Fig13` lock `v5_locked` values** (`21.58 ms`, `42.63%`, `v5` latency bars), disagreeing with `v8_rerun`. | `Fig01`, `Fig13` | Tied to §1 snapshot decision. |
| **B8** | **Model size vs. runtime RAM wording.** `480.2 KB` is the serialized Stage-1 `.joblib` file size; benchmark process memory is `~1.9–2.1 GB` RSS (`Table 6`). | `Table 6` | `F18` keeps file size and process RSS separate; avoid phrasing like "480 KB RAM". |
| **B9** | **`README.md` §4.1 HOG cell/bin wording.** `README.md` §4.1 states "`16×16` pixel blocks with `8×8` pixel cells, `8` orientation bins" (`14×14×9`). [`features.py`](../src/mango_edge_cv/features.py) `compute_hog_128` actually uses `8×8` cells of `16×16` pixels, `9` orientation bins, and `7×7 = 49` overlapping `2×2`-cell blocks (`49×36 = 1,764` D). | `features.py` L39–106, `F10` | Propose fixing `README.md` §4.1 prose with owner approval. |

---

## 3. Existing Figures Flagged (`EXISTING_FIGURES_AUDIT.md`)

All existing figures in [`results/figures/`](../results/figures/) are kept untouched. Three figures are flagged for optional text/label fixes in [`scripts/render_publication_diagrams.py`](../scripts/render_publication_diagrams.py) **pending owner approval**:

- `Fig02_Specimen_Clustering_Graph_Mechanism.png` — **KEEP + FLAG (B2)** (supplemented by `F03`, `F04`)
- `Fig08_BlockPCA_Dimensionality_Dilution_Solution.png` — **KEEP + FLAG (B5)** (supplemented by `F12`)
- `Fig10_TwoStage_Confidence_Gate_Architecture.png` — **KEEP + FLAG (B3, B4, B5)** (supplemented by `F13`, `F14`)

---

## 4. Code Behaviors Observed on Synthetic Leaves (Verify on Real Images)

From [`PROVENANCE_AND_DISCREPANCIES.md`](learning-guide/illustration_sources/docs/PROVENANCE_AND_DISCREPANCIES.md) (§C):

- **C1 — Glare gate saturation window:** `_usable_foreground_mask` excludes pixels with `V > 222` and `S < 30`, while the glare gate requires `V > 238` and `S < 38` inside `valid_mask` (`preprocessing.py`). Consequently, only highlights with `30 ≤ S < 38` count toward `r_glare`. Check real hit-rates on `MangoLeafBD`/`MLDID` before claiming general flash-glare removal.
- **C2 — `σ̂_MAD` vs. injected `σ`:** On white Gaussian noise, the `3×3` median-residual MAD estimator reads `~0.59 × σ` (e.g. injected `5 / 10 / 20` maps to `σ̂ ≈ 3.0 / 5.9 / 11.9`). Do not equate `σ̂` thresholds (`5.5 / 10.0`) with `Table 5` perturbation levels `σ`.
- **C3 — Canonical pose 180° ambiguity:** PCA eigenvectors lack a unique orientation sign, so `canonicalize_leaf_organ_image` can align the leaf tip to either left or right. Verify on real `MLDID` frames whether this affects spatial branches (`5-Patch`, `MGCT`).
- **C4 — Permissive `HSV cosine ≥ 0.992` chaining:** Single-linkage clustering can chain distinct leaves with similar colors, contributing to uneven fold sizes (`717 / 1,334 / 667 / 555 / 727`).
- **C5 — Overlapping bootstrap CIs (`Table 3`–`4`):** `M2` (`97.35%`, CI `[0.9607, 0.9848]`), `M10` (`97.91%`, CI `[0.9656, 0.9891]`), and the gated system (`98.47%`, CI `[0.9712, 0.9932]`) have substantially overlapping 95% bootstrap intervals.

---

## 5. Supporting Script Caveats (Verified in `scripts/`)

- **`scripts/run_full_pipeline.py` (L33, L55–60):** In the raw-dataset branch (`--mango-root`), `build_audited_manifest` is called with `MANGO_MAIN_CLASSES` (a list) as the `track_name` argument and `df_audit` is treated as a DataFrame even though [`audit.py`](../src/mango_edge_cv/audit.py) L205 returns a 3-tuple `(df, class_names, audit_df)`. In addition, `--mldid-root` is parsed on L33 and checked on L48, with no downstream execution block in `main()`.
- **`scripts/predict_single_image.py` (L61–75, L103–104):** If loading a pretrained `.joblib` model fails, the script falls back to fitting a demo model on synthetic Gaussian features (do not use fallback predictions for real diagnosis demos). Furthermore, `--canonical-pose` rotates the input before querying the standard source-view artifact rather than a separately trained canonical-pose classifier (`Table 7`).
- **`scripts/verify_locked_results.py`:** Performs 57 selected-value consistency assertions against [`results/tables/`](../results/tables/) and [`manifest_MANGO_audited.csv`](../results/manifests/manifest_MANGO_audited.csv); it is not a full pipeline re-run.
