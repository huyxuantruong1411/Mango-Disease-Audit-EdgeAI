# Dataset Preparation, Geometry Confounding, and Specimen Audit Guide

This document details the acquisition, directory layout, physical geometry characteristics, and specimen-cluster auditing procedure for the two mango foliar pathology benchmarks evaluated in this study: **`MangoLeafBD`** ($N = 4,000$, Bangladesh) and **`MLDID`** ($N = 3,000$, Bangladesh).

---

## 1. Primary Benchmark: `MangoLeafBD` ($N = 4,000$, 8 Classes)

- **Dataset Record:** Ali et al. (2022), *MangoLeafBD Dataset* (Version 1, published 30 August 2022), Mendeley Data, DOI [`10.17632/hxsnvwty3r.1`](https://doi.org/10.17632/hxsnvwty3r.1), **CC BY-NC 3.0** (around 1,800 distinct leaves across four mango orchards in Bangladesh, with remaining images produced via zoom and rotation).
- **Companion Dataset Paper:** Ahmed et al. (2023), *"MangoLeafBD: A comprehensive image dataset to classify diseased and healthy mango leaves"*, *Data in Brief*, Vol. 47, 108941, DOI [`10.1016/j.dib.2023.108941`](https://doi.org/10.1016/j.dib.2023.108941) ([Open full text — PMC9932726](https://pmc.ncbi.nlm.nih.gov/articles/PMC9932726/)).
- **Class Balance:** Exactly $500$ JPEG images per class across $8$ categories ($4,000$ images total):
  1. `Anthracnose` ($500$ images $\to 352$ unique specimen clusters, $29.6\%$ near-duplicate ratio)
  2. `Bacterial_Canker` ($500$ images $\to 275$ unique specimen clusters, $45.0\%$ near-duplicate ratio)
  3. `Cutting_Weevil` ($500$ images $\to 31$ unique specimen clusters, **$93.8\%$ near-duplicate ratio**)
  4. `Die_Back` ($500$ images $\to 95$ unique specimen clusters, **$81.0\%$ near-duplicate ratio**)
  5. `Gall_Midge` ($500$ images $\to 437$ unique specimen clusters, $12.6\%$ near-duplicate ratio)
  6. `Healthy` ($500$ images $\to 469$ unique specimen clusters, $6.2\%$ near-duplicate ratio)
  7. `Powdery_Mildew` ($500$ images $\to 427$ unique specimen clusters, $14.6\%$ near-duplicate ratio)
  8. `Sooty_Mold` ($500$ images $\to 468$ unique specimen clusters, $6.4\%$ near-duplicate ratio)

![Figure 15: Class-Wise Specimen Morphology, Resolution Confounding, and Chromatic Statistics on MangoLeafBD](../results/figures/Fig15_EDA_MangoLeafBD_EightClass_Specimens_and_Geometry.png)

### 1.1 Native Resolution and Aspect-Ratio Confounding ([`MangoLeafBD_ResolutionSummary.csv`](../results/eda/MangoLeafBD_ResolutionSummary.csv))

A critical finding of our Exploratory Data Analysis (`src/mango_edge_cv/eda.py`) is that `MangoLeafBD` images were captured across three distinct aspect ratios that correlate strongly with disease labels:
- **Landscape `320x240` ($1,415$ images, $35.38\%$):** Dominates `Gall_Midge` and `Sooty_Mold`.
- **Square `240x240` ($1,187$ images, $29.68\%$):** Dominates `Cutting_Weevil`, `Die_Back`, `Powdery_Mildew`, and `Anthracnose`.
- **Portrait `240x320` ($499$ images), `240x245` ($462$ images), `240x293` ($310$ images):** Dominates `Bacterial_Canker` and `Healthy`.

### 1.2 Visual Walkthrough: Specimen Audit and Group-Aware Splitting

<!-- BEGIN illustration F03 -->
![Steps of pHash and the HSV histogram with a table comparing five variants of one leaf.](learning-guide/assets/en/F03_phash_hsv_same_leaf.png)

*Figure 3. 64-bit pHash (Hamming distance ≤ 6) and HSV colour histogram (cosine ≥ 0.992); the OR rule links two images if either passes.*
<!-- END illustration F03 -->

<!-- BEGIN illustration F05 -->
![Random vs group split, the five fold sizes, and which component is fitted on which split.](learning-guide/assets/en/F05_split_protocol_group_kfold.png)

*Figure 5. Random split leaks (39.0%); StratifiedGroupKFold keeps each group in one split (0.0%); plus a table of which component learns from which split.*
<!-- END illustration F05 -->

---

## 2. External Cross-Dataset Benchmark: `MLDID` ($N = 3,000$, 5 Shared Classes)

- **Dataset Record:** Rahman et al. (2024), *Mango Leaf Disease Identification Dataset (MLDID)* (Version 1, published 27 July 2024), Mendeley Data, DOI [`10.17632/jpwtpv2c4s.1`](https://doi.org/10.17632/jpwtpv2c4s.1), **CC BY 4.0** (no companion peer-reviewed dataset paper identified on the official record).
- **Dataset Overview:** Independent field-acquired mango leaf disease collection collected across various regions of **Bangladesh** (`Resize mango leaf disease`), comprising $3,000$ images ($600$ images per class) across the $5$ shared classes.
- **Original Dataset Labels vs. Code Mapping:** The official Mendeley page writes the five class descriptions verbatim as *"Healthy Leaves"*, *"Gall Mid Disease"*, *"Die Back Disease"*, *"Bacterial Cancer Disease"*, and *"Anthracnose Disease"* (local directory folders: `healthy`, `Gall_Mid`, `Die_Back`, `Bacterial_Canker`, `Anthracnose`), mapped by repository code into `Healthy`, `Gall_Midge`, `Die_Back`, `Bacterial_Canker`, and `Anthracnose`.
- **Standardized Geometry ([`MLDID_ResolutionSummary.csv`](../results/eda/MLDID_ResolutionSummary.csv)):** All $3,000$ images are standardized to **$512\times512$ ($100.0\%$)** with arbitrary leaf orientations (vertical, diagonal, and horizontal poses) and distinct illumination/sharpness profiles compared to `MangoLeafBD`.

![Figure 16: Cross-Dataset Luminance Contrast and Optical Sharpness Shift (MangoLeafBD vs. MLDID)](../results/figures/Fig16_EDA_CrossDataset_Distribution_Shift_MangoLeafBD_vs_MLDID.png)

---

## 3. Expected Directory Structure for Full Raw Image Execution

Note that **you do not need the raw image folders to verify the locked Version 5 results or run inference demos**, because the repository already ships with the audited manifest ([`results/manifests/manifest_MANGO_audited.csv`](../results/manifests/manifest_MANGO_audited.csv)), all locked CSV tables ([`results/tables/`](../results/tables/)), and the pretrained `joblib` models ([`results/models/`](../results/models/)).

To re-extract all $7,000$ images from scratch via [`scripts/run_full_pipeline.py`](../scripts/run_full_pipeline.py), place the raw datasets at:

```text
data/
├── MangoLeafBD/
│   ├── Anthracnose/
│   ├── Bacterial Canker/
│   ├── Cutting Weevil/
│   ├── Die Back/
│   ├── Gall Midge/
│   ├── Healthy/
│   ├── Powdery Mildew/
│   └── Sooty Mould/
└── MLDID/
    ├── Anthracnose/
    ├── Bacterial Canker/
    ├── Die Back/
    ├── Gall Midge/
    └── Healthy/
```

---

## 4. Dataset License Notice

The repository's MIT License applies to the codebase only, not to third-party datasets:

> Dataset rights remain with their respective providers/authors. `MangoLeafBD` is distributed under **CC BY-NC 3.0** (non-commercial; DOI [`10.17632/hxsnvwty3r.1`](https://doi.org/10.17632/hxsnvwty3r.1)). `MLDID` is distributed under **CC BY 4.0** (DOI [`10.17632/jpwtpv2c4s.1`](https://doi.org/10.17632/jpwtpv2c4s.1)). Users must review and comply with each dataset's license terms before downloading, redistributing, or using the images. See [`CITATION_REFERENCES.md`](CITATION_REFERENCES.md) and [`../paper/references.bib`](../paper/references.bib).
