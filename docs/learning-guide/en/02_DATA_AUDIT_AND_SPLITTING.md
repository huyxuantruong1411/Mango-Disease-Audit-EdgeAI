# 02. Dataset Auditing and Group-Aware Splitting

## 1. The Two Datasets I Use

- **MangoLeafBD (Bangladesh — CC BY-NC 3.0):** `4,000` images across `8` classes (`500` images/class): `Anthracnose`, `Bacterial_Canker`, `Cutting_Weevil`, `Die_Back`, `Gall_Midge`, `Healthy`, `Powdery_Mildew`, and `Sooty_Mold` (dataset DOI [`10.17632/hxsnvwty3r.1`](https://doi.org/10.17632/hxsnvwty3r.1); companion paper Ahmed et al., 2023, DOI [`10.1016/j.dib.2023.108941`](https://doi.org/10.1016/j.dib.2023.108941)). The dataset record notes ~`1,800` distinct leaves with remaining frames generated via zoom and rotation. I use this dataset for training and in-domain evaluation.
- **MLDID (Bangladesh — CC BY 4.0):** `3,000` field images standardized to `512×512` (DOI [`10.17632/jpwtpv2c4s.1`](https://doi.org/10.17632/jpwtpv2c4s.1), Rahman et al., 2024) across the `5` shared classes, which I use exclusively for external cross-dataset testing. Note that the official Mendeley page writes the class labels verbatim as *"Healthy Leaves"*, *"Gall Mid Disease"*, *"Die Back Disease"*, *"Bacterial Cancer Disease"*, and *"Anthracnose Disease"*, which my code maps to `Healthy`, `Gall_Midge`, `Die_Back`, `Bacterial_Canker`, and `Anthracnose`. *(The repository's MIT License covers code only; both datasets retain their own licenses.)*

## 2. Why Random Splitting Leaks Specimen Identity

In studio benchmarks, multiple photographs of the same physical leaf are often captured under rotation, zoom, or burst shots. Standard random splitting places sibling views in both training and test splits, turning generalization evaluation into instance memorization.

In addition, my five-view shortcut audit (`Table 2`) shows that studio backdrops encode strong class signals: **background only (leaf masked out)** still achieves `94.84%` accuracy, four `32×32` corner patches reach `85.08%`, and 7 non-visual metadata values reach `59.14%` (against `12.50%` 8-class random chance).

## 3. Spotting "the Same Leaf" via pHash + HSV Histogram

In `src/mango_edge_cv/audit.py` (`compute_phash_and_hsv_signature`), I compare pairs of images within the same class using two complementary rules:

1. **64-bit DCT pHash:** Convert to grayscale, resize to `32×32`, compute 2D-DCT, and extract the top-left `8×8` low-frequency block. In `audit.py` line 36, the median is taken over the `49` entries `dct_mat[1:, 1:]` (excluding row 0 and column 0), and all `64` coefficients are thresholded against that median to form a 64-bit hash. Pairs match structurally if Hamming distance `≤ 6`. *(Note: `Fig02` has been updated from "63 AC coefficients" to `49` inner coefficients `dct[1:, 1:]` — see [`../../KNOWN_ISSUES.md`](../../KNOWN_ISSUES.md)).*
2. **Central-60% HSV histogram cosine similarity:** Because 90°/180° rotations permute DCT coordinates while leaving interior lesion color distributions intact, I crop the central 60% (`0.20..0.80`), resize to `64×64`, convert to HSV, summarize as an L2-normalized `12×8` (96-D) Hue–Saturation histogram, and compare via cosine similarity (`≥ 0.992`).
3. **OR adjacency rule:** Two images `i, j` in the same class are linked if `Hamming ≤ 6` **OR** `HSV cosine ≥ 0.992`.

<!-- BEGIN illustration F03 -->
![Steps of pHash and the HSV histogram with a table comparing five variants of one leaf.](../assets/en/F03_phash_hsv_same_leaf.png)

*Figure 3. 64-bit pHash (Hamming distance ≤ 6) and HSV colour histogram (cosine ≥ 0.992); the OR rule links two images if either passes.*
<!-- END illustration F03 -->

## 4. From Image Pairs to Specimen Groups

Running depth-first search (connected components) on each class graph assigns every component a `group_id`. According to `Table 1`, `4,000` `MangoLeafBD` images collapse into `2,554` unique specimen clusters (`1,446` near-duplicate siblings, or `36.15%`; `Cutting_Weevil` reaches `93.80%` and `Die_Back` reaches `81.00%`).

Limitation note: `HSV cosine ≥ 0.992` with single-linkage clustering is permissive and can chain distinct leaves with similar colors into large clusters. Over-merging is conservative against leakage, but it produces uneven fold sizes.

<!-- BEGIN illustration F04 -->
![Toy graph with DFS and a bar chart of real group counts per disease class.](../assets/en/F04_specimen_graph_groups.png)

*Figure 4. Graph of similar images → connected components = specimen groups; real data: 4,000 images collapse to 2,554 groups (Table 1).*
<!-- END illustration F04 -->

## 5. Splitting by Specimen Group (`StratifiedGroupKFold`)

Instead of random splitting—which leaks `39.0%` of multi-image clusters into the test split (`Table 1`)—I apply 5-fold `StratifiedGroupKFold` over `group_id`, keeping every specimen group in a single fold (`0.0%` overlap).

- In [`audit.py`](../../../src/mango_edge_cv/audit.py) and [`manifest_MANGO_audited.csv`](../../../results/manifests/manifest_MANGO_audited.csv): Fold 0 (`717` images) forms `Test_Orig`, Fold 1 (`1,334` images) forms `Val_Orig`, and Folds 2–4 (`1,949` images = `667 + 555 + 727`) form `Train_Orig`. *(`README.md` `Table 1` and `EXPERIMENTAL_RESULTS_V5.md` have been reconciled to `1,949 / 1,334 / 717` — see [`../../KNOWN_ISSUES.md`](../../KNOWN_ISSUES.md)).*
- **Which component learns from which split:** `StandardScaler`, `BlockPCACompressor`, and Stage-1/Stage-2 classifiers are fitted strictly on `Train_Orig`; temperature `T*` and gate threshold `τ` are tuned on `Val_Orig`; `Test_Orig` is held out for final reporting.

<!-- BEGIN illustration F05 -->
![Random vs group split, the five fold sizes, and which component is fitted on which split.](../assets/en/F05_split_protocol_group_kfold.png)

*Figure 5. Random split leaks (39.0%); StratifiedGroupKFold keeps each group in one split (0.0%); plus a table of which component learns from which split.*
<!-- replaces ../assets/en/02_audit_split.svg (keep or remove the old reference) -->
<!-- END illustration F05 -->
