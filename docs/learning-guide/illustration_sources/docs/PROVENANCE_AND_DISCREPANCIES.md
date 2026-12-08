# Provenance of numbers and discrepancies found

Pack prepared against repo commit `8bab164c567e1ae4c53c380e6102777507df44cb` (2026-11-13) plus files supplied by the owner (v5 and v8_eda notebooks, `Table1…7` CSV, learning-guide pack).
**Nothing here was "fixed" in the figures.** Every figure prints the value of the snapshot named in its footer. Items below are for the owner/agent to verify.

## A. Two result snapshots exist

| Snapshot | Where it comes from | Used by |
|---|---|---|
| `v5_locked` | `results/tables/Table1…8` in the repo (byte-identical to the v5 CSVs), README, `docs/EXPERIMENTAL_RESULTS_V5.md`, existing `Fig01–Fig16`, `verify_locked_results.py` | **default** figures in `figures/` |
| `v8_rerun` | `Table1…7` CSV supplied by the owner alongside `Agri_EdgeAI_Mango_Research_fixed_v8_eda.ipynb` (the v8 notebook outputs contain these values: e.g. 41.17, 27.66) | alternative renders in `figures_alt_v8_rerun/` |

Tables 1, 2 and 5 are identical. Tables 3, 4, 6, 7 differ in **92 cells** (full list: `SNAPSHOT_DIFF.csv`). The differences that change a *message*:

| Item | v5_locked | v8_rerun |
|---|---|---|
| Proposed Stage-1 end-to-end mean latency (Table 6) | **21.58 ms** | 27.66 ms |
| MobileNetV3-Small latency (Table 6) | 48.70 ms | **16.69 ms** → faster than the proposed pipeline |
| Process RSS of the proposed pipeline (Table 6) | 1,859 MB | 2,069 MB |
| Canonical-pose in-domain accuracy (Table 7) | 96.04 % | 97.36 % |
| MLDID canonical-pose zero-shot accuracy (Table 7) | 42.63 % | 41.17 % |
| MLDID canonical-pose + CORAL (Table 7) | 31.43 % | 31.03 % |
| ResNet50 MLDID zero-shot accuracy (Table 6) | 63.97 % | 52.40 % |
| Table 3 M3 accuracy / M11 macro-F1 | 83.40 / 0.9549 | 83.68 / 0.9559 |
| Table 4 τ=0.75 routed % | 2.23 | 2.37 |
| Table 6 external columns for the *proposed* rows | filled | empty (NaN) |

**Consequence:** the claim "the proposed pipeline is faster than the CNN baselines" holds in v5_locked but **not** in v8_rerun. The notebooks README calls the v5 notebook canonical; the owner must decide which snapshot the paper/repo should show. Until then: default = v5_locked.

## B. Inconsistencies inside the repository (verify; do not silently reconcile)

| # | Observation | Evidence | Suggested action |
|---|---|---|---|
| B1 | **Split sizes.** README (Table 1 summary) and `EXPERIMENTAL_RESULTS_V5.md` say **2,795 / 595 / 610** (train/val/test) and "N = 610 held-out test frames" for latency. The audited manifest has **Train_Orig 1,949 / Val_Orig 1,334 / Test_Orig 717**. Reported accuracies are multiples of 1/717 (e.g. 706/717 = 98.47 %, 702/717 = 97.91 %); they are *not* possible with 610 images. | `results/manifests/manifest_MANGO_audited.csv` (`split_group`, `fold_id`); arithmetic | Check which numbers the notebook prints; correct the prose after owner approval. F05 shows the manifest values (717/1,334/1,949). |
| B2 | **Fig02 text** says pHash threshold is the median of "63 AC coefficients"; code uses `np.median(dct[1:,1:])` over the 8×8 block = **49** coefficients (first row and column excluded) and then compares all 64 coefficients. | `audit.py`, F03 | Verify in notebook §6; fix string in `render_publication_diagrams.py` if confirmed. |
| B3 | **Fig10 hyper-parameters** (LR C=0.35, SVM C=4.0 γ=scale, MLP α=1e-3, cosine-kNN k=11) disagree with `models.py` **and** the v5 notebook (SVM C=3.0 RBF balanced; MLP (128,) α=0.5; kNN k=7 distance-weighted cosine; LR C chosen on validation from a grid). The new figures avoid printing these values. | `models.py` L160–210, notebook regex | Verify then correct Fig10 text, or remove the hyper-parameter line. |
| B4 | **Fig10 title** uses "Selective Risk **Guarantee**"; the project's own terminology policy says the gate is *not* a guarantee. | Fig10, learning-guide README | Rename to "Selective-Risk Trade-off". |
| B5 | **Macro-F1 of M10:** Fig08 and Fig10 show 0.9780; Table 3/Table 4 show **0.9789**. | Fig08, Fig10 vs Tables | Verify and correct the text. |
| B6 | `learning-guide/make_diagrams.py` domain-shift chart uses v5 numbers but omits the 20 % chance level and the fact that Table 7 is a **5-class** experiment (the 99.34 % bar is not the 8-class result). | `make_diagrams.py` | Superseded by F17. |
| B7 | Fig01 prints "21.58 ms" and "42.63 %", Fig13 prints v5 latency breakdown — consistent with v5_locked, inconsistent with v8_rerun. | Fig01, Fig13 | Part of the snapshot decision in §A. |
| B8 | The footprint wording "480.2 KB" is the **model file** of Stage 1. The benchmark process uses ≈1.9–2.1 GB RSS (Table 6). Avoid "480 KB RAM". | Table 6 | F18 separates the two. |

## C. Behaviours observed while running the real code on synthetic leaves (verify on real images before claiming)

| # | Observation | How observed | Why it matters |
|---|---|---|---|
| C1 | **Glare gate may rarely trigger.** `_usable_foreground_mask` treats pixels with V>222 and S<30 as background; the glare rule needs V>238 **and** S<38 *inside* the foreground. A neutral-white highlight (S<30) gave ratio 0 (no repair); a slightly tinted highlight (S≈33) gave 2.8 % and was repaired. | `assets.py` experiments | Only highlights with 30 ≤ S < 38 are counted. Check the gate's hit-rate on real MangoLeafBD/MLDID images before describing it as "glare removal". |
| C2 | **σ̂ is not the injected σ.** On white noise the MAD estimate computed from the 3×3 median residual reads ≈ 0.59 × σ (injected 5/10/20 → σ̂ 3.0/5.9/11.9), so the 5.5/10 thresholds act on σ̂. | F07, `META['noise']` | Table 5's σ is the injected value; do not equate it with σ̂. |
| C3 | **Canonical pose has a 180° ambiguity.** The PCA eigenvector sign is arbitrary: rotated leaves ended up tip-left (inputs at ~0°, ~35°) or tip-right (~80°). | F16 | 5-Patch and MGCT depend on left/right layout; test on real data whether this affects MLDID accuracy. |
| C4 | **HSV-cosine ≥ 0.992 is permissive.** A different synthetic leaf with similar colours was linked (cos 0.9969); single-linkage can chain. Over-merging is safe against leakage but makes fold sizes uneven (real folds: 717 / 1,334 / 667 / 555 / 727). | F03, F04, manifest | Explains uneven splits; mention as a limitation. |
| C5 | In Table 3, M2 (HSV+LBP, 80 D) already reaches 97.35 % vs 97.91 % for the full 303-D system; bootstrap CIs of Stage 1 vs gated vs full ensemble overlap strongly. | Tables 3–4 | F12/F14/F19 state this plainly; keep it in captions. |

## D. How each figure's numbers are sourced

See `FIGURE_CATALOG.md` (column "Source data / code"). Rules used:
1. Numbers in result charts are read from `data/snapshot_*/Table*.csv` at build time (`lib.table(n)`); change snapshot with `build.py --snapshot v8_rerun`.
2. Numbers in algorithm walkthroughs (pHash distances, MAD estimates, LBP/HOG maps, canonical pose angles) are **computed by the real repo functions** on synthetic leaves by `tools/assets.py` and stored in `src_html/assets/meta.json`.
3. Teaching toys (graph A–G, 3×3 patches, ECE/McNemar/AURC examples, Stage-2 probabilities of "Image B", PCA scatter) are hand-made and labelled "toy / giả lập" in the figure.
