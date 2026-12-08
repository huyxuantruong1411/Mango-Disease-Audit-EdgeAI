# 00. How to Read This Learning Guide

In this guide, I walk through the entire **Mango-Disease-Audit-EdgeAI** project in an approachable way for any reader with basic programming and machine learning background—from core Computer Vision concepts to exact implementation details.

## Recommended Reading Order

1. **Chapter 01 ([`01_PROBLEM_AND_ARCHITECTURE.md`](01_PROBLEM_AND_ARCHITECTURE.md)):** Overview of the problem, data flow, and the seven terminology conventions I follow throughout the project.
2. **Chapter 02 ([`02_DATA_AUDIT_AND_SPLITTING.md`](02_DATA_AUDIT_AND_SPLITTING.md)):** Why studio datasets can produce inflated accuracy (specimen leakage and background shortcuts) and how I use pHash + HSV clustering to prevent leakage.
3. **Chapter 03 ([`03_IMAGE_PREPROCESSING_AND_QUALITY_GATES.md`](03_IMAGE_PREPROCESSING_AND_QUALITY_GATES.md)):** How heuristic foreground segmentation isolates the leaf and how three conditional quality gates handle noise, glare, and low contrast.
4. **Chapter 04 ([`04_FEATURE_EXTRACTION.md`](04_FEATURE_EXTRACTION.md)):** How a `128×128` image becomes a `2,003`-dimensional vector across seven handcrafted branches.
5. **Chapter 05 ([`05_DIMENSION_REDUCTION_AND_CLASSIFICATION.md`](05_DIMENSION_REDUCTION_AND_CLASSIFICATION.md)):** How Block-PCA (`2,003 → 303` dimensions), Temperature Scaling, and the two-stage confidence gate work.
6. **Chapter 06 ([`06_EXPERIMENTS_METRICS_AND_DOMAIN_SHIFT.md`](06_EXPERIMENTS_METRICS_AND_DOMAIN_SHIFT.md)):** How to interpret `Table 1`–`Table 7` accurately, including Canonical Leaf Pose, CORAL, and single-core Edge CPU trade-offs.
7. **Chapter 07 ([`07_CODE_MAP_FAQ_AND_LIMITATIONS.md`](07_CODE_MAP_FAQ_AND_LIMITATIONS.md)):** Code map linking concepts to modules/notebooks, answers to common questions, and honest system limitations.
8. **Reference ([`08_GLOSSARY_AND_FORMULAS.md`](08_GLOSSARY_AND_FORMULAS.md)):** Quick lookup of terms, symbols, and formulas.

## Source-of-Truth Rule

- **Canonical notebook:** According to [`notebooks/README.md`](../../../notebooks/README.md), [`notebooks/Agri_EdgeAI_Mango_Research_fixed_v5.ipynb`](../../../notebooks/Agri_EdgeAI_Mango_Research_fixed_v5.ipynb) is the primary executed submission artifact (`SEED = 20261022`).
- **Modular package (`src/mango_edge_cv/`):** Provides supporting modular code for unit tests and CLI demos. Where minor details differ between the notebook and modular helpers, I document them in [`../../KNOWN_ISSUES.md`](../../KNOWN_ISSUES.md).
- **Numbers in this guide:** Transcribed from the `v5_locked` CSV tables in [`results/tables/`](../../../results/tables/). All leaf pictures drawn in the 20 new illustrations (`F01`–`F20`) are **synthetic leaves** generated procedurally; every figure footer states this explicitly.
