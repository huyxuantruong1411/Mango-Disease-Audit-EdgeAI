# Where each figure goes

Insert the ready-made blocks from `snippets/<lang>/<chapter>.md` (they use the relative path `../assets/<lang>/F##_*.png`, valid from `docs/learning-guide/<lang>/`). Place a figure **after the section/paragraph it illustrates**; suggested anchors (search for the heading text in the chapter; if wording differs, put it after the closest explanation of the same concept):

| Chapter (vi / en file) | Figures in order | Anchor suggestion |
|---|---|---|
| 01 `01_BAI_TOAN_VA_KIEN_TRUC.md` / `01_PROBLEM_AND_ARCHITECTURE.md` | **F01** (replaces `01_architecture.svg`), **F02** | F01 where the architecture/data-flow diagram is; F02 after the "what this is / is not" or terminology paragraph |
| 02 `02_DU_LIEU_AUDIT_VA_CHIA_TAP.md` / `02_DATA_AUDIT_AND_SPLITTING.md` | **F03**, **F04**, **F05** (replaces `02_audit_split.svg`) | F03 after pHash/HSV explanation; F04 after graph/connected components; F05 after the splitting section |
| 03 `03_XU_LY_ANH_VA_QUALITY_GATE.md` / `03_IMAGE_PREPROCESSING_AND_QUALITY_GATES.md` | **F06**, **F07** (replaces `03_quality_gates.svg`) | F06 after ROI segmentation; F07 after the three gates |
| 04 `04_TRICH_XUAT_DAC_TRUNG.md` / `04_FEATURE_EXTRACTION.md` | **F08** (replaces `04_feature_dimensions.svg`), **F09**, **F10**, **F11** | F08 at the start (overview) ; F09 after LBP; F10 after HOG; F11 after 5-Patch/MGCT/quality |
| 05 `05_GIAM_CHIEU_VA_PHAN_LOAI.md` / `05_DIMENSION_REDUCTION_AND_CLASSIFICATION.md` | **F12**, **F13**, **F14** (replaces `05_two_stage_gate.svg`) | F12 after Block-PCA; F13 after temperature scaling/calibration; F14 after the confidence gate |
| 06 `06_THUC_NGHIEM_METRICS_VA_DOMAIN_SHIFT.md` / `06_EXPERIMENTS_METRICS_AND_DOMAIN_SHIFT.md` | **F15**, **F16**, **F17** (replaces `06_domain_shift.svg`), **F18**, **F19** | F15 at the start (metrics); F16 before external evaluation; F17 after Table 7 discussion; F18 after Table 6; F19 at the end as a summary |
| 07 `07_BAN_DO_CODE_CAU_HOI_VA_GIOI_HAN.md` / `07_CODE_MAP_FAQ_AND_LIMITATIONS.md` | **F20** | after the code map table |

Other targets (one image + caption each, EN version unless the file is Vietnamese): root `README.md` → `snippets/ROOT_README_SECTION.*.md` (F01, F05, F12, F14, F17 as a new "Visual guide" section; keep all existing content); `docs/DATASET_PREPARATION.md` → F03, F05; `docs/METHODOLOGY_AND_MATH.md` → F06, F07, F10, F12; `docs/learning-guide/README.md` → one sentence + link to `illustration_sources/docs/FIGURE_CATALOG.md`.
For files outside `docs/learning-guide/vi|en/` adjust the relative path (e.g. from the repo root: `docs/learning-guide/assets/en/F01_pipeline_one_image.png`).

## Old-reference replacement table
| Old (SVG) | New (PNG) |
|---|---|
| `../assets/<lang>/01_architecture.svg` | `../assets/<lang>/F01_pipeline_one_image.png` |
| `../assets/<lang>/02_audit_split.svg` | `../assets/<lang>/F05_split_protocol_group_kfold.png` |
| `../assets/<lang>/03_quality_gates.svg` | `../assets/<lang>/F07_quality_gates_three.png` |
| `../assets/<lang>/04_feature_dimensions.svg` | `../assets/<lang>/F08_seven_branches_ledger.png` |
| `../assets/<lang>/05_two_stage_gate.svg` | `../assets/<lang>/F14_confidence_gate_walkthrough.png` |
| `../assets/<lang>/06_domain_shift.svg` | `../assets/<lang>/F17_domain_shift_coral.png` |

## Caption rule
Keep the caption text from the snippet (it names the protocol/dataset). If a chapter already quotes a number that contradicts a figure, do **not** edit either; add the item to the discrepancy list.
