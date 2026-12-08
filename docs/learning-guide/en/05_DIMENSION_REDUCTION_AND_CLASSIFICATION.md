# 05. Block-PCA Compression and Two-Stage Classification

## 1. Energy-Balanced Block-PCA (`2,003 → 303` D)

Feeding the raw `2,003`-dimensional vector directly into a linear classifier lets `1,764` HOG dimensions (carrying high-frequency edge noise) overwhelm the `239` color–texture dimensions by a `7.38 : 1` ratio. In `Table 3`, `M2` (HSV+LBP, `80` D) reaches `97.35%`, whereas appending HOG (`M4`, `1,844` D) drops accuracy to `86.61%`, and adding the remaining branches (`M9`, `2,003` D) only reaches `92.05%`.

I implemented `BlockPCACompressor` in [`models.py`](../../../src/mango_edge_cv/models.py) to resolve this dimensionality dilution in three steps (all fitted strictly on `Train_Orig`):

1. **Split blocks:** Fit separate Z-score standardizers on `x_ct` (`239` D) and `x_hog` (`1,764` D).
2. **Compress HOG only:** Project `x_hog` onto its top `k = 64` principal components (`PCA(n_components=64)`), leaving the `239` color–texture–quality dimensions intact.
3. **Balance RMS energy (`γ = 0.45`):** Rescale the compressed HOG block by `α_hog = 0.45 · RMS(X_ct) / RMS(Z_hog)` and concatenate to `239 + 64 = 303` D.

This drives `M10` up from `92.05%` (`M9`) to `97.91%` (`Table 3`, exact McNemar `p < 0.0001`). Note, however, that I also highlight that the 95% bootstrap confidence intervals of `M2` (`[0.9607, 0.9848]`), `M10` (`[0.9656, 0.9891]`), and the gated system (`[0.9712, 0.9932]`) overlap substantially.

<!-- BEGIN illustration F12 -->
![Energy bars, Block-PCA flow, PCA intuition and the ablation chart.](../assets/en/F12_block_pca_balance.png)

*Figure 12. HOG holds 88% of dimensions; compress it alone 1,764 → 64 and balance energy with factor 0.45; ablation evidence M2/M4/M9/M10.*
<!-- END illustration F12 -->

## 2. Temperature Scaling and ECE (Probability Calibration)

A classifier can achieve high top-1 accuracy while still being poorly calibrated (overconfident or underconfident), which distorts threshold-based routing.

In `CalibratedConfidenceGatedSystem` ([`models.py`](../../../src/mango_edge_cv/models.py)), I rescale Stage-1 logits by a scalar temperature `T` (`P_1 = softmax(s_1 / T)`), which sharpens or softens probabilities without changing the argmax class ranking. `T*` is selected by minimizing validation Negative Log-Likelihood (NLL) over a `61`-point grid in `[0.25, 4.0]` (`T* = 0.758`, achieving `ECE = 0.0094` in `Table 4`). **Expected Calibration Error (ECE)** measures the weighted average gap between predicted confidence and empirical accuracy across `15` probability bins.

<!-- BEGIN illustration F13 -->
![Softmax-with-temperature example, NLL curve, a toy ECE table and the real ECE values.](../assets/en/F13_temperature_scaling_ece.png)

*Figure 13. Temperature T sharpens/softens probabilities (never the label); T* minimises NLL on Validation; ECE measures how well confidence matches accuracy.*
<!-- END illustration F13 -->

## 3. Two-Stage Confidence Gate (`τ = 0.65`)

Using calibrated Stage-1 probabilities `P_1` (L2-regularized Logistic Regression, `C` tuned on `Val_Orig`):

- **Fast path (`max(P_1) ≥ 0.65`):** Accept Stage-1 immediately (`98.47%` of `MangoLeafBD` test images, `0.48 ms` classifier time in `Table 6`).
- **Slow path (`max(P_1) < 0.65`):** Escalate only `1.53%` of borderline cases (`Table 4`) to a heterogeneous Stage-2 ensemble (`0.55 · P_SVM + 0.30 · P_MLP + 0.15 · P_kNN`; in [`models.py`](../../../src/mango_edge_cv/models.py): RBF-SVM `C=3.0`, MLP `(128,)` `α=0.5`, Cosine-kNN `k=7`) and blend `0.30 · P_1 + 0.70 · P_2`, reaching `98.47%` in-domain test accuracy (`0.9836` Macro-F1, `AURC = 0.00158`).

**Terminology note:** I use the confidence gate as a selective compute routing rule—**not** a correctness guarantee, and **not** open-set recognition capable of rejecting non-leaf images or unseen diseases.

<!-- BEGIN illustration F14 -->
![Three example images, a Stage-2 calculation table and the threshold trade-off chart.](../assets/en/F14_confidence_gate_walkthrough.png)

*Figure 14. τ = 0.65: confident images take the fast path; borderline ones go to Stage 2 (0.30·P₁ + 0.70·P₂); the τ trade-off from Table 4.*
<!-- replaces ../assets/en/05_two_stage_gate.svg (keep or remove the old reference) -->
<!-- END illustration F14 -->
