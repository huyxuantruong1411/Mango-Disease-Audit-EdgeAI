# Known Issues, Snapshot Provenance, and Discrepancy Log

This document tracks the canonical snapshot choice, reconciled prose/figure discrepancies, and remaining implementation/script caveats alongside the bilingual illustration pack ([`docs/learning-guide/`](learning-guide/README.md)). **No research code in `src/`, canonical notebooks (`notebooks/`), unit tests (`tests/`), locked result tables (`results/tables/`), manifests (`results/manifests/`), models (`results/models/`), or paper artifacts (`paper/`) were modified.**

---

## 1. Canonical Result Snapshot (`v5_locked`)

Two table snapshots exist in [`learning-guide/illustration_sources/data/`](learning-guide/illustration_sources/data/):

- **`v5_locked` (Locked Canonical Default):** Byte-identical to [`results/tables/Table1..8.csv`](../results/tables/), matching the primary submission notebook [`notebooks/Agri_EdgeAI_Mango_Research_fixed_v5.ipynb`](../notebooks/Agri_EdgeAI_Mango_Research_fixed_v5.ipynb), [`scripts/verify_locked_results.py`](../scripts/verify_locked_results.py) (`57/57`), and existing `Fig01–Fig16`. **Selected as the official snapshot for this repository.**
- **`v8_rerun` (Reference Archive Only):** Supplied re-run CSVs (`Table1..7`) aligned with outputs in [`notebooks/Agri_EdgeAI_Mango_Research_fixed_v8_eda.ipynb`](../notebooks/Agri_EdgeAI_Mango_Research_fixed_v8_eda.ipynb). Tables 1, 2, and 5 are identical; Tables 3, 4, 6, and 7 differ in **92 cells** (full diff: [`SNAPSHOT_DIFF.csv`](learning-guide/illustration_sources/docs/SNAPSHOT_DIFF.csv)), with alternative figure renders preserved in [`learning-guide/illustration_sources/figures_alt_v8_rerun/`](learning-guide/illustration_sources/figures_alt_v8_rerun/).

Key differences between `v5_locked` (official) and `v8_rerun` (archived) for reader awareness:

| Item | `v5_locked` (Official) | `v8_rerun` (Archived) | Impact |
|---|---|---|---|
| **Table 6 — Latency ranking** (Proposed Stage-1 vs. MobileNetV3-Small) | **21.58 ms** vs. 48.70 ms | 27.66 ms vs. **16.69 ms** | "Proposed pipeline is faster than CNN baselines" holds in `v5_locked`, not in `v8_rerun`. |
| **Table 7 — Canonical-pose accuracy** (in-domain / MLDID zero-shot) | 96.04% / **42.63%** | **97.36%** / 41.17% | Slightly higher in-domain canonical accuracy and lower external zero-shot accuracy in `v8_rerun`. |
| **Table 6 — ResNet50 external MLDID zero-shot accuracy** | **63.97%** | 52.40% | Proposed rows' external columns in `Table 6` are filled in `v5_locked` and empty (`NaN`) in `v8_rerun`. |

---

## 2. Discrepancies Reconciled vs. Open Notes

From [`PROVENANCE_AND_DISCREPANCIES.md`](learning-guide/illustration_sources/docs/PROVENANCE_AND_DISCREPANCIES.md) (§B) and repository verification:

| ID | Issue | Resolution / Status on `docs/illustration-pack` |
|---|---|---|
| **B1** | **Split sizes mismatch.** `README.md` (`Table 1`), `EXPERIMENTAL_RESULTS_V5.md`, and `Table 6` prose previously stated `2,795 / 595 / 610` (`N = 610` test frames), whereas [`manifest_MANGO_audited.csv`](../results/manifests/manifest_MANGO_audited.csv) and `v5` notebook cell 42 use **Train_Orig 1,949 / Val_Orig 1,334 / Test_Orig 717** (`Measured samples: 717`). | **Resolved in prose.** Updated `README.md` (`Table 1` per-class & totals, §6.2 `N = 717`) and `docs/EXPERIMENTAL_RESULTS_V5.md` to match `manifest_MANGO_audited.csv` and `v5` notebook cell 42. |
| **B2** | **`Fig02`, `README.md` §2.1, and `METHODOLOGY_AND_MATH.md` §1.1** stated pHash median was taken over "63 AC coefficients", whereas `audit.py` L36 and `v5` notebook cell 12 compute `np.median(dct_mat[1:, 1:])` over **49** inner coefficients. | **Resolved.** Updated `scripts/render_publication_diagrams.py`, regenerated `Fig02`, and aligned `README.md` §2.1 and `docs/METHODOLOGY_AND_MATH.md` §1.1. |
| **B3** | **`Fig10`, `README.md` §5.1, and `METHODOLOGY_AND_MATH.md` §4** listed `LR C=0.35`, `SVM C=4.0`, `MLP α=1e-3`, `kNN k=11`, whereas `models.py` L160–210 and `v5` notebook cell 29 use validation-tuned `LR C`, `SVC(C=3.0, class_weight='balanced')`, `MLP(alpha=0.5)`, and `kNN(n_neighbors=7)`. | **Resolved.** Updated `scripts/render_publication_diagrams.py`, regenerated `Fig10`, and aligned `README.md` §5.1 and `docs/METHODOLOGY_AND_MATH.md` §4. |
| **B4** | **`Fig10` title wording** used `"Selective Risk Guarantee"`, contradicting the terminology policy. | **Resolved.** Renamed to `"Selective-Risk Trade-off"` in `scripts/render_publication_diagrams.py` and regenerated `Fig10`. |
| **B5** | **Macro-F1 transcription (`Fig08`, `Fig10`)** printed `0.9780` for `M10` (and `0.9718` for `M2` in `Fig08`) instead of `0.9789` (and `0.9739`) from `Table 3`/`Table 4`. | **Resolved.** Updated `scripts/render_publication_diagrams.py` and regenerated `Fig08` and `Fig10`. |
| **B6** | **Legacy SVG domain-shift chart (`make_diagrams.py`)** omitted the `20%` chance baseline and 5-class `Table 7` context. | **Resolved (superseded).** Chapters embed PNG illustration `F17` instead of legacy SVGs (`make_diagrams.py` kept as legacy only). |
| **B7** | **`Fig01` and `Fig13` values** (`21.58 ms`, `42.63%`, `v5` latency bars) match `v5_locked`. | **Confirmed aligned** with official `v5_locked` snapshot (§1). |
| **B8** | **Model size vs. runtime RAM wording.** `480.2 KB` is the serialized Stage-1 `.joblib` file size, whereas benchmark process memory is `~1.86 GB` RSS (`Table 6`). | **Open writing guideline.** `F18` and `learning-guide` chapters explicitly separate model file size from process RSS; avoid phrasing like `"480 KB RAM"`. |
| **B9** | **`README.md` §4.1 HOG geometry** misprinted `16×16` blocks / `8×8` cells / `8` bins (`14×14×9`), whereas `features.py` `compute_hog_128` uses `8×8` cells (`16×16` px), `9` orientation bins, and `49` `2×2`-cell blocks (`49×36 = 1,764` D). | **Resolved.** Updated `README.md` §4.1 to match `features.py`. |
| **B10** | **Table 4 transcription typos (`README.md` §5.2, `EXPERIMENTAL_RESULTS_V5.md` §3)** slightly differed from `Table4_Confidence_Gated_and_Calibration.csv` at `tau >= 0.75` and `Random-Split Reference`. | **Resolved.** Aligned `README.md` Table 4 and `docs/EXPERIMENTAL_RESULTS_V5.md` §3 verbatim with `Table 4` CSV. |
| **B11** | **Bibliography, MLDID provenance, license scope, and Table 8 alignment.** Earlier `README.md`, `DATASET_PREPARATION.md`, `paper/references.bib`, `CITATION.cff`, and `Table 8` listed MLDID as India, omitted separate dataset DOIs/licenses (`CC BY-NC 3.0` / `CC BY 4.0`), included unverified/misattributed `.bib` records, and mismatched `Table 8` rows. | **Resolved.** Reconciled against verified Mendeley/publisher records in [`CITATION_REFERENCES.md`](CITATION_REFERENCES.md) and [`../paper/references.bib`](../paper/references.bib); updated MLDID to Bangladesh (`10.17632/jpwtpv2c4s.1`), updated `Table 8` CSV/LaTeX/README, and switched self-citation to `CITATION.cff` software metadata (`truong2026mangoedgeai`), while `Table1..7.csv` remain byte-identical to `v5_locked`. |

---

## 3. Existing Figures Updated (`scripts/render_publication_diagrams.py`)

Only the three flagged figures in [`results/figures/`](../results/figures/) were updated and regenerated via `python scripts/render_publication_diagrams.py --only fig02 fig08 fig10` (plus [`publication_diagrams_showcase.html`](../results/figures/publication_diagrams_showcase.html)); all other `Fig*` and `Figure*` PNGs remain untouched:

- [`Fig02_Specimen_Clustering_Graph_Mechanism.png`](../results/figures/Fig02_Specimen_Clustering_Graph_Mechanism.png) — updated pHash median wording (B2).
- [`Fig08_BlockPCA_Dimensionality_Dilution_Solution.png`](../results/figures/Fig08_BlockPCA_Dimensionality_Dilution_Solution.png) — updated `M2` (`0.9739`) and `M10` (`0.9789`) Macro-F1 labels (B5).
- [`Fig10_TwoStage_Confidence_Gate_Architecture.png`](../results/figures/Fig10_TwoStage_Confidence_Gate_Architecture.png) — updated Stage-1/Stage-2 hyper-parameters (B3), `"Selective-Risk Trade-off"` title (B4), and `0.9789` Macro-F1 label (B5).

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
