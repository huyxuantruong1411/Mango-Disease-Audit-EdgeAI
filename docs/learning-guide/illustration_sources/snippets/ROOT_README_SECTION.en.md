<!-- BEGIN visual-guide-en -->
## Visual guide

The figures below explain the pipeline from first principles. All 20 figures and the detailed explanations live in the [learning guide](docs/learning-guide/README.md).

![Seven-step diagram from a mango-leaf photo to a disease label with data shapes at each step.](docs/learning-guide/assets/en/F01_pipeline_one_image.png)

*Figure 1. One image through the system: standardise → leaf ROI + 3 quality gates → 7 feature branches (2,003 D) → Block-PCA (303 D) → Stage 1 → confidence gate → Stage 2 (if needed).*

![Random vs group split, the five fold sizes, and which component is fitted on which split.](docs/learning-guide/assets/en/F05_split_protocol_group_kfold.png)

*Figure 5. Random split leaks (39.0%); StratifiedGroupKFold keeps each group in one split (0.0%); plus a table of which component learns from which split.*

![Energy bars, Block-PCA flow, PCA intuition and the ablation chart.](docs/learning-guide/assets/en/F12_block_pca_balance.png)

*Figure 12. HOG holds 88% of dimensions; compress it alone 1,764 → 64 and balance energy with factor 0.45; ablation evidence M2/M4/M9/M10.*

![Three example images, a Stage-2 calculation table and the threshold trade-off chart.](docs/learning-guide/assets/en/F14_confidence_gate_walkthrough.png)

*Figure 14. τ = 0.65: confident images take the fast path; borderline ones go to Stage 2 (0.30·P₁ + 0.70·P₂); the τ trade-off from Table 4.*

![Table 7 chart with the chance level, a protocol-naming table and CORAL intuition.](docs/learning-guide/assets/en/F17_domain_shift_coral.png)

*Figure 17. In-domain ≈ 99% but MLDID only ≈ 31–43% (chance = 20%); CORAL is unsupervised transductive adaptation, not zero-shot.*

<!-- END visual-guide-en -->