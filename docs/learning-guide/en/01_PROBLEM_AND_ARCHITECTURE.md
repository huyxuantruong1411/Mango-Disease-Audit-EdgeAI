# 01. Problem Statement and System Architecture

## 1. What Problem Does This System Solve?

In this project, I tackle **mango leaf disease image classification** under constrained single-core edge CPU resources. Given one leaf photograph (8 classes in `MangoLeafBD` or 5 shared classes for external cross-dataset evaluation on `MLDID`), the pipeline outputs a predicted disease label and calibrated class probabilities.

My design addresses four core engineering and scientific questions:

1. **Dataset trustworthiness:** Do rotated, zoomed, or burst photographs of the same physical leaf leak across train and test splits? Do studio paper backgrounds create non-biological shortcuts?
2. **Optical robustness at the edge:** How can sensor noise, flash glare, or dark shadows be repaired without degrading clean images?
3. **Compactness and speed:** Can handcrafted features + classical machine learning compete on single-core CPUs without multi-megabyte deep CNN backbones?
4. **Domain shift from studio to field:** How well does a model trained on studio photos (`MangoLeafBD`) generalize to independent field images (`MLDID`)?

## 2. How One Image Flows Through the Pipeline

During inference, an RGB leaf image passes through five main stages that I structured as follows:

1. **Standardization:** Center-crop (`r = 0.88`) and resize to `256×256×3`.
2. **Leaf ROI + 3 quality gates:** Compute a binary foreground mask via a heuristic HSV + CIE-LAB salience rule, then conditionally evaluate three restoration gates (MAD sensor noise, specular glare, foreground `L*` contrast).
3. **Seven-branch feature extraction (`128×128` → `2,003` D):** Reuse one `3×3` Sobel pass to compute HSV (`52`), CIE-LAB (`57`), LBP (`28`), 5-Patch (`45`), quality vector `q` (`7`), MGCT (`50`), and HOG (`1,764`).
4. **Block-PCA compression (`2,003 → 303` D):** Keep the `239` color-texture-quality features intact, project `1,764` D HOG onto `64` principal components, and balance RMS energy with factor `γ = 0.45`.
5. **Two-stage confidence-gated classification:**
   - **Stage 1 (fast path):** L2-regularized Logistic Regression with Temperature Scaling (`T* = 0.758`). If max calibrated probability `p_max ≥ τ = 0.65`, return immediately (`98.47%` of `MangoLeafBD` test images in Table 4).
   - **Stage 2 (slow path):** Only uncertain samples (`p_max < 0.65`, `1.53%` of test frames) escalate to a nonlinear ensemble (RBF-SVM, MLP-128, Cosine-kNN) blended as `0.30 · P1 + 0.70 · P2`.

<!-- BEGIN illustration F01 -->
![Seven-step diagram from a mango-leaf photo to a disease label with data shapes at each step.](../assets/en/F01_pipeline_one_image.png)

*Figure 1. One image through the system: standardise → leaf ROI + 3 quality gates → 7 feature branches (2,003 D) → Block-PCA (303 D) → Stage 1 → confidence gate → Stage 2 (if needed).*
<!-- replaces ../assets/en/01_architecture.svg (keep or remove the old reference) -->
<!-- END illustration F01 -->

## 3. What This Project Is — and Is Not

To keep the technical scope crystal clear, I adhere to the following boundaries:

- It is **image classification** — **not** object detection or lesion localization.
- Leaf isolation is **heuristic foreground segmentation** — **not** a trained segmentation neural network such as U-Net.
- Feature extraction and classification use **handcrafted features + classical machine learning** — **not** an end-to-end CNN.
- The `98.47%` accuracy (Table 4) is a **within-dataset (in-domain)** result on `MangoLeafBD`, distinct from **zero-shot cross-dataset evaluation** on `MLDID` (`42.63%`, Table 7) and **transductive unsupervised CORAL adaptation** (`31.43%`, Table 7).
- The confidence gate (`τ = 0.65`) is a selective compute mechanism — **not** a correctness guarantee and **not** open-set recognition for unseen diseases.
- `480.2 KB` is the serialized Stage-1 model file size on disk, whereas benchmark process RAM is ~`1,859 MB` RSS (`Table 6`, `v5_locked`).

<!-- BEGIN illustration F02 -->
![Two-column table contrasting what the project is and is not.](../assets/en/F02_scope_is_and_is_not.png)

*Figure 2. Seven 'is / is not' statement pairs for precise wording when describing the project.*
<!-- END illustration F02 -->
