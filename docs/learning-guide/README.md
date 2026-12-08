# Mango Disease Audit EdgeAI — Learning & Defense Documentation Pack

This pack is a bilingual companion guide for the repository [Mango-Disease-Audit-EdgeAI](https://github.com/huyxuantruong1411/Mango-Disease-Audit-EdgeAI). It is written for a reader who may know basic programming and machine learning but may not be comfortable with advanced computer-vision or statistical terminology.

## What this pack is — and is not

- It is a **teaching-oriented explanation** of the repository: what each idea means, why it is used, how the code applies it, what output it produces, and what its limitations are.
- It is not a replacement for the implementation, the research notebook, or a formal scientific paper.
- It does not claim that every method is novel. Many methods are established techniques; the project combines and adapts them into one pipeline.
- Repository-specific values are transcribed from the checked-in `v5_locked` source and CSV artifacts under [`results/tables/`](../../results/tables/). Before a paper submission, regenerate or verify results from the canonical notebook.

## Recommended reading order

Read the Vietnamese or English directory from `00` to `07`. Each language directory contains the same topics, figure IDs, and corresponding terminology.

| Order | Vietnamese | English | Main question answered |
|---|---|---|---|
| 00 | [`vi/00_HUONG_DAN_DOC.md`](vi/00_HUONG_DAN_DOC.md) | [`en/00_HOW_TO_READ.md`](en/00_HOW_TO_READ.md) | How do I study this project without getting lost? |
| 01 | [`vi/01_BAI_TOAN_VA_KIEN_TRUC.md`](vi/01_BAI_TOAN_VA_KIEN_TRUC.md) | [`en/01_PROBLEM_AND_ARCHITECTURE.md`](en/01_PROBLEM_AND_ARCHITECTURE.md) | What problem is solved and how does data flow? |
| 02 | [`vi/02_DU_LIEU_AUDIT_VA_CHIA_TAP.md`](vi/02_DU_LIEU_AUDIT_VA_CHIA_TAP.md) | [`en/02_DATA_AUDIT_AND_SPLITTING.md`](en/02_DATA_AUDIT_AND_SPLITTING.md) | Why can a high test score be misleading, and how is leakage audited? |
| 03 | [`vi/03_XU_LY_ANH_VA_QUALITY_GATE.md`](vi/03_XU_LY_ANH_VA_QUALITY_GATE.md) | [`en/03_IMAGE_PREPROCESSING_AND_QUALITY_GATES.md`](en/03_IMAGE_PREPROCESSING_AND_QUALITY_GATES.md) | What happens to pixels before feature extraction? |
| 04 | [`vi/04_TRICH_XUAT_DAC_TRUNG.md`](vi/04_TRICH_XUAT_DAC_TRUNG.md) | [`en/04_FEATURE_EXTRACTION.md`](en/04_FEATURE_EXTRACTION.md) | How does an image become 2,003 numbers? |
| 05 | [`vi/05_GIAM_CHIEU_VA_PHAN_LOAI.md`](vi/05_GIAM_CHIEU_VA_PHAN_LOAI.md) | [`en/05_DIMENSION_REDUCTION_AND_CLASSIFICATION.md`](en/05_DIMENSION_REDUCTION_AND_CLASSIFICATION.md) | Why 303 dimensions, and how do the two classification stages work? |
| 06 | [`vi/06_THUC_NGHIEM_METRICS_VA_DOMAIN_SHIFT.md`](vi/06_THUC_NGHIEM_METRICS_VA_DOMAIN_SHIFT.md) | [`en/06_EXPERIMENTS_METRICS_AND_DOMAIN_SHIFT.md`](en/06_EXPERIMENTS_METRICS_AND_DOMAIN_SHIFT.md) | What do the experiments prove, and what do they not prove? |
| 07 | [`vi/07_BAN_DO_CODE_CAU_HOI_VA_GIOI_HAN.md`](vi/07_BAN_DO_CODE_CAU_HOI_VA_GIOI_HAN.md) | [`en/07_CODE_MAP_FAQ_AND_LIMITATIONS.md`](en/07_CODE_MAP_FAQ_AND_LIMITATIONS.md) | Where is each concept implemented, and how should I answer questions? |
| — | [`vi/08_THUAT_NGU_VA_CONG_THUC.md`](vi/08_THUAT_NGU_VA_CONG_THUC.md) | [`en/08_GLOSSARY_AND_FORMULAS.md`](en/08_GLOSSARY_AND_FORMULAS.md) | Quick lookup of terms, symbols, and formulas. |

## Illustrations

Chapters `01` through `07` embed **20 bilingual PNG illustrations** (`F01`–`F20`, 1,800 px wide) stored in [`assets/vi/`](assets/vi/) and [`assets/en/`](assets/en/). Each figure walks through one mechanism step by step with worked numeric examples.

- **Synthetic leaves vs. real code:** The leaf pictures drawn inside the new illustrations are **synthetic** (procedurally generated; never describe them as `MangoLeafBD` or `MLDID` photos), while intermediate maps (pHash, segmentation masks, MAD noise residuals, LBP, HOG, canonical pose) are computed by the repository's actual `src/mango_edge_cv` functions.
- **Result snapshot:** All numeric charts in the default figures use the **`v5_locked`** snapshot (`results/tables/Table*.csv`). Alternative `v8_rerun` renders are preserved in [`illustration_sources/figures_alt_v8_rerun/`](illustration_sources/figures_alt_v8_rerun/).
- **Catalogue and regeneration:** See the complete figure list, captions, and provenance in [`illustration_sources/docs/FIGURE_CATALOG.md`](illustration_sources/docs/FIGURE_CATALOG.md) and rebuild instructions in [`illustration_sources/docs/REGENERATE.md`](illustration_sources/docs/REGENERATE.md).
- **Legacy SVG generator:** [`make_diagrams.py`](make_diagrams.py) is kept as a **legacy** script; the six earlier SVG box diagrams (`01_architecture.svg` through `06_domain_shift.svg`) have been superseded in the chapters by PNG illustrations `F01`, `F05`, `F07`, `F08`, `F14`, and `F17`.

## Additional resources

- [`REFERENCES.md`](REFERENCES.md): background literature and official library documentation.
- [`illustration_sources/docs/PROVENANCE_AND_DISCREPANCIES.md`](illustration_sources/docs/PROVENANCE_AND_DISCREPANCIES.md): provenance of `v5_locked` vs. `v8_rerun` numbers and observed repository discrepancies.
- [`../KNOWN_ISSUES.md`](../KNOWN_ISSUES.md): repository-level summary of snapshot choices, prose/figure discrepancies, and code behaviors to verify on real images.

## Source-of-truth rule

For the original research experiment, [`notebooks/README.md`](../../notebooks/README.md) identifies [`notebooks/Agri_EdgeAI_Mango_Research_fixed_v5.ipynb`](../../notebooks/Agri_EdgeAI_Mango_Research_fixed_v5.ipynb) as the primary executed submission notebook. The modular package under [`src/mango_edge_cv/`](../../src/mango_edge_cv/) is a supporting implementation and testing surface. Do not silently assume byte-for-byte parity between every notebook cell and every modular function; compare them when a precise implementation detail matters.

For reported results, use the checked-in CSV files under [`results/tables/`](../../results/tables/) (`v5_locked`) as the values explicitly transcribed in this guide, and cross-check them with the canonical v5 notebook before publication. [`scripts/verify_locked_results.py`](../../scripts/verify_locked_results.py) performs selected-value consistency checks against those CSVs/manifest, which is not the same as rerunning all experiments from raw images.

## Important terminology policy

Use careful language throughout study and defense:

- Say **image classification**, not object detection.
- Say **heuristic foreground segmentation**, not a trained segmentation neural network.
- Say **handcrafted feature extraction + classical machine learning**, not an end-to-end CNN.
- Say **within-dataset / in-domain result** for `MangoLeafBD` test results.
- Say **zero-shot cross-dataset evaluation** for `MLDID` results without target-label training.
- Say **transductive unsupervised adaptation** for the CORAL experiment, because unlabeled target features are used.
- Do not describe the confidence gate threshold as a correctness guarantee or as open-set recognition.

## Repository and references

Repository: https://github.com/huyxuantruong1411/Mango-Disease-Audit-EdgeAI
