# Background references for the learning guide

These references explain the datasets and general techniques used in the project. The repository-specific implementation may differ from a textbook or third-party library, so use the project code and locked notebooks as the authority for exact parameters and processing order. For the full verified bibliography and audit notes, see [`../CITATION_REFERENCES.md`](../CITATION_REFERENCES.md) and [`../../paper/references.bib`](../../paper/references.bib).

## Datasets used by the experiments

1. **MangoLeafBD (Primary 8-class dataset, Bangladesh — CC BY-NC 3.0):**
   - Dataset record: Ali, S., Ibrahim, M., Ahmed, S. I., Nadim, M., Mizanur, M. R., Shejunti, M. M., & Jabid, T. (2022). *MangoLeafBD Dataset* (Version 1). Mendeley Data. https://doi.org/10.17632/hxsnvwty3r.1 (4,000 images across 8 classes; ~1,800 distinct leaves with additional zoom/rotation images; non-commercial license **CC BY-NC 3.0**).
   - Companion dataset paper: Ahmed, S. I., Ibrahim, M., Nadim, M., Rahman, M., Shejunti, M. M., Jabid, T., & Ali, S. (2023). MangoLeafBD: A comprehensive image dataset to classify diseased and healthy mango leaves. *Data in Brief*, 47, 108941. https://doi.org/10.1016/j.dib.2023.108941 (Open full text: https://pmc.ncbi.nlm.nih.gov/articles/PMC9932726/).
2. **MLDID (External 5-class dataset, Bangladesh — CC BY 4.0):**
   - Dataset record: Rahman, M. M., kowser ahmed kowser, Islam, M., & Arefin, A. S. S. M. N. (2024). *Mango Leaf Disease Identification Dataset (MLDID)* (Version 1). Mendeley Data. https://doi.org/10.17632/jpwtpv2c4s.1 (3,000 images at `512 × 512`, collected in Bangladesh; **CC BY 4.0**). Note: the Mendeley record displays class labels verbatim as *"Healthy Leaves"*, *"Gall Mid Disease"*, *"Die Back Disease"*, *"Bacterial Cancer Disease"*, and *"Anthracnose Disease"*, mapped in repository code to `Healthy`, `Gall_Midge`, `Die_Back`, `Bacterial_Canker`, and `Anthracnose`.

> **License separation:** The repository's MIT License applies to the codebase only; third-party datasets remain governed by CC BY-NC 3.0 (`MangoLeafBD`) and CC BY 4.0 (`MLDID`).

## Image auditing and perceptual similarity

3. Zauner, C. (2010). *Implementation and Benchmarking of Perceptual Image Hash Functions*. Master's thesis, University of Applied Sciences Upper Austria. https://www.phash.org/docs/pubs/thesis_zauner.pdf
4. OpenCV / pHash reference implementation (algorithmic background): https://github.com/aetilius/pHash

## Image processing and quality estimation

5. Otsu, N. (1979). *A Threshold Selection Method from Gray-Level Histograms*. IEEE Transactions on Systems, Man, and Cybernetics, 9(1), 62–66. https://doi.org/10.1109/TSMC.1979.4310076
6. OpenCV, Image Thresholding tutorial: https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html
7. OpenCV, Morphological Transformations tutorial: https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html
8. OpenCV, color spaces overview: https://opencv.org/color-spaces-in-opencv/
9. Zuiderveld, K. (1994). *Contrast Limited Adaptive Histogram Equalization*. In *Graphics Gems IV* (pp. 474–485). Morgan Kaufmann. https://doi.org/10.1016/B978-0-12-336156-1.50061-6 (API: https://docs.opencv.org/4.x/d6/db6/classcv_1_1CLAHE.html)
10. Donoho, D. L., & Johnstone, I. M. (1994). *Ideal spatial adaptation by wavelet shrinkage*. Biometrika, 81(3), 425–455. https://doi.org/10.1093/biomet/81.3.425 (Background for robust MAD noise-scale estimation; the project applies MAD to a `3 × 3` median-filter residual.)
11. Leys, C., Ley, C., Klein, O., Bernard, P., & Licata, L. (2013). *Detecting outliers: Do not use standard deviation around the mean, use absolute deviation around the median*. Journal of Experimental Social Psychology, 49(4), 764–766. https://doi.org/10.1016/j.jesp.2013.03.013

## Handcrafted image features

12. Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). *Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns*. IEEE TPAMI, 24(7), 971–987. https://doi.org/10.1109/TPAMI.2002.1017623
13. Dalal, N., & Triggs, B. (2005). *Histograms of Oriented Gradients for Human Detection*. CVPR, 886–893. https://doi.org/10.1109/CVPR.2005.177

## Machine learning, splitting, and classifiers

14. scikit-learn, `StratifiedGroupKFold`: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html
15. scikit-learn, cross-validation guide: https://scikit-learn.org/stable/modules/cross_validation.html
16. scikit-learn, `StandardScaler`: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
17. scikit-learn, `PCA`: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
18. scikit-learn classifier APIs: [`LogisticRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html), [`SVC`](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html), [`KNeighborsClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html), [`MLPClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)
19. Cortes, C., & Vapnik, V. (1995). *Support-vector networks*. Machine Learning, 20, 273–297. https://doi.org/10.1007/BF00994018

## Probability calibration, selective routing, domain shift, and statistics

20. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. ICML / PMLR 70, 1321–1330. https://proceedings.mlr.press/v70/guo17a.html
21. Geifman, Y., & El-Yaniv, R. (2017). *Selective Classification for Deep Neural Networks*. NeurIPS 30. https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html
22. Sun, B., Feng, J., & Saenko, K. (2016). *Return of Frustratingly Easy Domain Adaptation*. AAAI, 2058–2065. https://doi.org/10.1609/AAAI.V30I1.10306
23. Moreno-Torres, J. G., Raeder, T., Alaiz-Rodríguez, R., Chawla, N. V., & Herrera, F. (2012). *A unifying view on dataset shift in classification*. Pattern Recognition, 45(1), 521–530. https://doi.org/10.1016/j.patcog.2011.06.019
24. Geirhos, R., et al. (2020). *Shortcut learning in deep neural networks*. Nature Machine Intelligence, 2, 665–673. https://doi.org/10.1038/s42256-020-00257-z
25. Efron, B., & Tibshirani, R. (1986). *Bootstrap methods for standard errors, confidence intervals, and other measures of statistical accuracy*. Statistical Science, 1(1), 54–75. https://doi.org/10.1214/ss/1177013815
26. McNemar, Q. (1947). *Note on the sampling error of the difference between correlated proportions or percentages*. Psychometrika, 12(2), 153–157. https://doi.org/10.1007/BF02295996

## Repository-specific primary sources

27. Original v5 notebook: https://github.com/huyxuantruong1411/Mango-Disease-Audit-EdgeAI/blob/main/notebooks/Agri_EdgeAI_Mango_Research_fixed_v5.ipynb
28. Notebook artifact guide: https://github.com/huyxuantruong1411/Mango-Disease-Audit-EdgeAI/blob/main/notebooks/README.md
29. Dataset preparation guide: https://github.com/huyxuantruong1411/Mango-Disease-Audit-EdgeAI/blob/main/docs/DATASET_PREPARATION.md
30. Mathematical methodology guide: https://github.com/huyxuantruong1411/Mango-Disease-Audit-EdgeAI/blob/main/docs/METHODOLOGY_AND_MATH.md
31. Results tables: https://github.com/huyxuantruong1411/Mango-Disease-Audit-EdgeAI/tree/main/results/tables
