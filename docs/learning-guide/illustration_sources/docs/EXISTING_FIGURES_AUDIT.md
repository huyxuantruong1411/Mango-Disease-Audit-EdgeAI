# Audit of the figures that already exist in the repo

Decision legend: **KEEP** = leave file and references untouched · **KEEP + SUPPLEMENT** = keep, and add the listed new figure beside it · **KEEP + FLAG** = keep file, record issue in `KNOWN_ISSUES` (fix only with owner approval).
I reviewed Fig01, 02, 03, 08, 09, 10, 11, 13, 14 visually; the others are pipeline-generated plots/real-specimen panels that I had no reason to change.

| File (`results/figures/`) | Type | Decision | Note |
|---|---|---|---|
| `Fig01_System_Overview_Macro.png` | text cards + thumbnails | KEEP + SUPPLEMENT with **F01** | Numbers are v5_locked (21.58 ms, 42.63 %). F01 adds tensor shapes and the fast/slow path. |
| `Fig02_Specimen_Clustering_Graph_Mechanism.png` | real specimens | KEEP + FLAG (B2) + SUPPLEMENT **F03, F04** | "63 AC coefficients" vs 49 in code. |
| `Fig03_Cluster_Distribution_and_Split_Leakage.png` | data chart | KEEP | Data-driven. F04 adds a toy graph; F05 adds fold sizes. |
| `Fig04_FiveView_Background_Shortcut_VisualProof.png` | real specimens | KEEP | Evidence for Table 2. |
| `Fig05_Hybrid_ROI_Segmentation_StepByStep.png` | real specimens | KEEP + SUPPLEMENT **F06** | F06 adds the Otsu histogram, formula and morphology intuition. |
| `Fig06_Quality_Gate_MAD_Glare_CLAHE_Proof.png` | real specimens | KEEP + SUPPLEMENT **F07** | F07 adds thresholds and a hand-computed MAD example. |
| `Fig07_Seven_Feature_Branches_Visual_Maps.png` | real maps | KEEP + SUPPLEMENT **F08–F11** | |
| `Fig07b_Feature_Block_Attribution.png` | data chart | KEEP | |
| `Fig08_BlockPCA_Dimensionality_Dilution_Solution.png` | text cards | KEEP + FLAG (B5) + SUPPLEMENT **F12** | Macro-F1 0.9780 vs Table 3 0.9789. No visual mechanism in the old figure. |
| `Fig09_Progressive_Ablation_Trajectory_M1_M11.png` | data chart | KEEP | |
| `Fig10_TwoStage_Confidence_Gate_Architecture.png` | text cards | KEEP + FLAG (B3, B4, B5) + SUPPLEMENT **F13, F14** | Hyper-parameters differ from code; title says "Guarantee". Until fixed, prefer F14 in README/guide. |
| `Fig11_Gate_Threshold_Sweep_and_Calibration.png` | data chart | KEEP | |
| `Fig12_MultiSeverity_Perturbation_Robustness.png` | data chart | KEEP | F07 shows one slice (σ = 10). |
| `Fig13_CPU_Latency_Breakdown_and_Edge_Footprint.png` | data chart | KEEP + SUPPLEMENT **F18** | v5 latency; see snapshot note A. |
| `Fig14_CrossDataset_Canonical_Pose_and_CORAL.png` | real images | KEEP + SUPPLEMENT **F16, F17** | |
| `Fig15_…EDA…`, `Fig16_…EDA…` | EDA charts | KEEP | Added by the v8_eda notebook section 6.4. |
| `Figure1…Figure7_*.png` | composites | KEEP | `Figure1`, `Figure3`, `Figure5`, `Figure6` are **byte-identical** to `Fig01`, `Fig07b`, `Fig13`, `Fig14`; `Figure2`, `Figure4`, `Figure7` are unique composites. Do not delete. |
| `docs/learning-guide/assets/{vi,en}/01…06_*.svg` | simple box diagrams | **REPLACE references** by F01, F05, F07, F08, F14, F17 | SVG files may stay as legacy. `06_domain_shift.svg` lacks chance level and the 5-class note. |

## Why not regenerate the old figures?
They are produced by `scripts/render_publication_diagrams.py` / `visualization.py` from run outputs and real specimens; rebuilding them is a research-code change and would risk altering pinned results. The new pack therefore sits *beside* them.
