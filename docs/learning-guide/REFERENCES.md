# Background references for the learning guide

These references explain the general techniques used in the project. The repository-specific implementation may differ from a textbook or third-party library, so use the project code as the authority for exact parameters and processing order.

## Image auditing and perceptual similarity

1. Zauner, C. (2010). *Implementation and Benchmarking of Perceptual Image Hash Functions*. Master's thesis, University of Applied Sciences Upper Austria. https://www.phash.org/docs/pubs/thesis_zauner.pdf
2. OpenCV / pHash reference implementation: https://github.com/aetilius/pHash

## Image processing

3. Otsu, N. (1979). *A Threshold Selection Method from Gray-Level Histograms*. IEEE Transactions on Systems, Man, and Cybernetics, 9(1), 62–66. https://doi.org/10.1109/TSMC.1979.4310076
4. OpenCV, Image Thresholding tutorial: https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html
5. OpenCV, color spaces overview: https://opencv.org/color-spaces-in-opencv/
6. Zuiderveld, K. (1994). *Contrast Limited Adaptive Histogram Equalization*. In Graphics Gems IV. Background reference for CLAHE.
7. Donoho, D. L. & Johnstone, I. M. (1994). *Ideal spatial adaptation by wavelet shrinkage*. Biometrika, 81(3), 425–455. DOI: https://doi.org/10.1093/biomet/81.3.425. Background for robust MAD scale estimation. The project applies the MAD scale estimator to a median-filter residual, not directly to wavelet coefficients.

## Handcrafted image features

8. Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). *Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns*. IEEE TPAMI, 24(7), 971–987. https://doi.org/10.1109/TPAMI.2002.1017623
9. Dalal, N. & Triggs, B. (2005). *Histograms of Oriented Gradients for Human Detection*. CVPR, 886–893. https://doi.org/10.1109/CVPR.2005.177

## Machine learning and data splitting

10. scikit-learn, `StratifiedGroupKFold`: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html
11. scikit-learn, cross-validation guide: https://scikit-learn.org/stable/modules/cross_validation.html
12. scikit-learn, `StandardScaler`: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
13. scikit-learn, `PCA`: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
14. scikit-learn API reference: https://scikit-learn.org/stable/api/

## Probability calibration and domain adaptation

15. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. ICML / PMLR 70, 1321–1330. https://proceedings.mlr.press/v70/guo17a.html
16. Sun, B., Feng, J., & Saenko, K. (2016). *Return of Frustratingly Easy Domain Adaptation*. AAAI, 2058–2065. https://doi.org/10.1609/AAAI.V30I1.10306

## Repository-specific primary sources

17. Original v5 notebook: https://github.com/huyxuantruong1411/Mango-Disease-Audit-EdgeAI/blob/main/notebooks/Agri_EdgeAI_Mango_Research_fixed_v5.ipynb
18. Notebook artifact guide: https://github.com/huyxuantruong1411/Mango-Disease-Audit-EdgeAI/blob/main/notebooks/README.md
19. Dataset preparation guide: https://github.com/huyxuantruong1411/Mango-Disease-Audit-EdgeAI/blob/main/docs/DATASET_PREPARATION.md
20. Mathematical methodology guide: https://github.com/huyxuantruong1411/Mango-Disease-Audit-EdgeAI/blob/main/docs/METHODOLOGY_AND_MATH.md
21. Results tables: https://github.com/huyxuantruong1411/Mango-Disease-Audit-EdgeAI/tree/main/results/tables
