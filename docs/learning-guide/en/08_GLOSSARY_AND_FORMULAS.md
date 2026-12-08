# 08. Glossary and Compact Formulas

Below I summarize the key terms, symbols, and core equations for quick lookup while reading the codebase or earlier chapters.

## 1. Quick Glossary

| Term | Concise Definition in This Repository |
|---|---|
| **Specimen-identity leakage** | Sibling views (rotations/zooms) of the same physical leaf appearing in both train and test splits, inflating accuracy. |
| **pHash-64** | `64`-bit perceptual hash from the `8×8` low-frequency 2D-DCT block of a `32×32` grayscale image; `audit.py` takes the median over the `49` entries `dct_mat[1:, 1:]`. |
| **Heuristic foreground segmentation** | Rule-based leaf masking via HSV+LAB salience, Otsu thresholding, and morphology (`segment_plant_organ_roi`), not a trained neural network. |
| **MAD (`σ̂_MAD`)** | Robust noise scale estimator using the Median Absolute Deviation of `3×3` median-filter residuals divided by `0.6745`. |
| **LBP `riu2`** | Rotation-invariant uniform Local Binary Patterns: `256` 8-bit neighbor codes mapped via lookup table to `10` bins. |
| **Shared-Sobel HOG** | Single `3×3` Sobel pass on `128×128`, accumulated over `8×8` cells (`16×16` px), `9` orientation bins, `49` overlapping `2×2` blocks × `36` = `1,764` D. |
| **Block-PCA (`γ = 0.45`)** | Projects only HOG (`1,764 → 64`), keeps `239` color-texture-quality features intact, and balances block RMS energy into `303` D. |
| **Temperature Scaling (`T*`)** | Divides Stage-1 logits by scalar `T*` (`0.758`) before `softmax`, tuned on `Val_Orig` to calibrate probabilities without changing predicted class order. |
| **ECE / AURC** | ECE measures 15-bin calibration error; AURC measures area under the risk–coverage curve (lower is better). |
| **Canonical Leaf Pose** | Rotates the segmented leaf so its pixel-coordinate PCA principal axis is horizontal (subject to 180° left/right sign ambiguity). |
| **Zero-shot vs. Transductive CORAL** | Zero-shot (`42.63%`): no `MLDID` data used in training/alignment. CORAL (`31.43%`): uses unlabeled `MLDID` target features to align covariances (transductive). |

## 2. Core Equations

- **Specimen Graph Edge Criterion (`audit.py`):**

$$
(i, j) \in E_c \iff \big(d_{\text{Hamming}}(I_i, I_j) \le 6\big) \lor \big(s_{\text{cos}}(I_i, I_j) \ge 0.992\big)
$$

- **Hybrid Leaf Salience Map (`preprocessing.py`):**

$$
S_{\text{roi}}(x, y) = \text{clip}\big(0.60 \cdot S_{\text{HSV}}(x, y) + 1.25 \cdot C^{\ast}(x, y),\; 0,\; 255\big)
$$

- **Block-PCA Energy Balancing (`models.py`):**

$$
\alpha_{\text{hog}} = 0.45 \cdot \frac{\text{RMS}(\tilde{\mathbf{X}}_{\text{ct}})}{\text{RMS}(\mathbf{Z}_{\text{hog}}) + 10^{-8}}, \qquad \mathbf{z} = \begin{bmatrix} \tilde{\mathbf{x}}_{\text{ct}} \\ \alpha_{\text{hog}}\mathbf{z}_{\text{hog}} \end{bmatrix} \in \mathbb{R}^{303}
$$

- **Two-Stage Confidence Gate (`τ = 0.65`, `models.py`):**

$$
P_{\text{final}}(y \mid \mathbf{z}) = \begin{cases}
P_1(y \mid \mathbf{z}) & \text{if } \max_c P_1(y = c \mid \mathbf{z}) \ge 0.65, \\
0.30\,P_1(y \mid \mathbf{z}) + 0.70\,P_2(y \mid \mathbf{z}) & \text{otherwise.}
\end{cases}
$$
