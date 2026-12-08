<!-- BEGIN illustration F12 -->
![Energy bars, Block-PCA flow, PCA intuition and the ablation chart.](../assets/en/F12_block_pca_balance.png)

*Figure 12. HOG holds 88% of dimensions; compress it alone 1,764 → 64 and balance energy with factor 0.45; ablation evidence M2/M4/M9/M10.*
<!-- END illustration F12 -->

<!-- BEGIN illustration F13 -->
![Softmax-with-temperature example, NLL curve, a toy ECE table and the real ECE values.](../assets/en/F13_temperature_scaling_ece.png)

*Figure 13. Temperature T sharpens/softens probabilities (never the label); T* minimises NLL on Validation; ECE measures how well confidence matches accuracy.*
<!-- END illustration F13 -->

<!-- BEGIN illustration F14 -->
![Three example images, a Stage-2 calculation table and the threshold trade-off chart.](../assets/en/F14_confidence_gate_walkthrough.png)

*Figure 14. τ = 0.65: confident images take the fast path; borderline ones go to Stage 2 (0.30·P₁ + 0.70·P₂); the τ trade-off from Table 4.*
<!-- replaces ../assets/en/05_two_stage_gate.svg (keep or remove the old reference) -->
<!-- END illustration F14 -->
