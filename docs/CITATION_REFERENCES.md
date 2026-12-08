# Verified datasets, papers, and technical references

Repository: [Mango-Disease-Audit-EdgeAI](https://github.com/huyxuantruong1411/Mango-Disease-Audit-EdgeAI)  
Prepared: 2026-12-08  

This file separates (1) the exact datasets used, (2) primary sources supporting the methods implemented in the repository, (3) related mango-disease literature, and (4) software documentation. A source is not evidence that the repository implemented the cited method exactly as described in that source: the repository code and locked notebooks remain authoritative for implementation details and parameter values. See also [`../paper/references.bib`](../paper/references.bib).

## 1. Datasets used by the experiments

### 1.1 MangoLeafBD — primary eight-class dataset

- **Dataset record:** [Mendeley Data — MangoLeafBD Dataset, Version 1](https://data.mendeley.com/datasets/hxsnvwty3r/1)
- **Persistent identifier:** [https://doi.org/10.17632/hxsnvwty3r.1](https://doi.org/10.17632/hxsnvwty3r.1)
- **Companion dataset paper:** [https://doi.org/10.1016/j.dib.2023.108941](https://doi.org/10.1016/j.dib.2023.108941)
- **Open full text:** [PubMed Central — PMC9932726](https://pmc.ncbi.nlm.nih.gov/articles/PMC9932726/)
- **Published:** 30 August 2022, Version 1.
- **Dataset size:** 4,000 JPG images; eight classes, 500 images per class. The record says around 1,800 images depict distinct leaves and the remaining images were produced by zooming and rotation where needed.
- **Collection location stated by the record:** four mango orchards in Bangladesh.
- **License stated by the record:** **CC BY-NC 3.0**. This is non-commercial; do not imply that the repository's MIT code license also licenses these images.
- **Class names in the dataset record:** Anthracnose, Bacterial Canker, Cutting Weevil, Die Back, Gall Midge, Healthy, Powdery Mildew, Sooty Mould.

**Dataset paper citation**  
Ahmed, S. I., Ibrahim, M., Nadim, M., Rahman, M. M., Shejunti, M. M., Jabid, T., & Ali, M. S. (2023). MangoLeafBD: A comprehensive image dataset to classify diseased and healthy mango leaves. *Data in Brief, 47*, 108941. https://doi.org/10.1016/j.dib.2023.108941

Cite both the **dataset record** (`ali2022mangoleafbd`) and its **Data in Brief paper** (`ahmed2023mangoleafbd`): they are related but distinct records.

### 1.2 Mango Leaf Disease Identification Dataset (MLDID) — external dataset

- **Dataset record:** [Mendeley Data — Mango Leaf Disease Identification Dataset (MLDID), Version 1](https://data.mendeley.com/datasets/jpwtpv2c4s/1)
- **Persistent identifier:** [https://doi.org/10.17632/jpwtpv2c4s.1](https://doi.org/10.17632/jpwtpv2c4s.1)
- **Published:** 27 July 2024, Version 1.
- **Dataset size:** 3,000 images, 512 × 512 pixels; five classes, 600 images per class.
- **Class names as written on the dataset page:** Healthy Leaves, Gall Mid Disease, Die Back Disease, Bacterial Cancer Disease, Anthracnose Disease (local directory folders: `healthy`, `Gall_Mid`, `Die_Back`, `Bacterial_Canker`, `Anthracnose`, mapped in code to `Healthy`, `Gall_Midge`, `Die_Back`, `Bacterial_Canker`, `Anthracnose`).
- **Collection location stated by the record:** various regions of **Bangladesh**.
- **License stated by the record:** **CC BY 4.0**.
- **Contributors as displayed on the record:** Md Mizanur Rahman; kowser ahmed kowser; Mohidul Islam; Abu Shahed Shah Md Nazmul Arefin.

**Provenance verification note:** the local external dataset directory (`Resize mango leaf disease`, 5 folders: `Anthracnose`, `Bacterial_Canker`, `Die_Back`, `Gall_Mid`, `healthy`, 600 images/class, 3,000 total, `512 × 512`) matches the official Mendeley record for DOI `10.17632/jpwtpv2c4s.1` (**Bangladesh**, CC BY 4.0). Earlier repository prose incorrectly referred to MLDID as originating from India; repository documentation and LaTeX captions have been updated to **Bangladesh**.

**No companion peer-reviewed dataset paper was identified in the official dataset record.** Cite the Mendeley dataset record itself (`rahman2024mldid`) unless the dataset authors provide a separate publication.

### 1.3 Dataset license notice for the repository

The repository's MIT license covers the repository code, not the third-party image datasets:

> Dataset rights remain with their respective providers/authors. MangoLeafBD is distributed under CC BY-NC 3.0 (see its Mendeley Data record). MLDID is distributed under CC BY 4.0 (see its Mendeley Data record). Users must review and comply with the dataset-specific license terms before downloading, redistributing, or using the images, especially for commercial purposes.

## 2. Primary papers supporting the implemented methods

These are the core methodological references corresponding to the current learning guide and research pipeline.

### 2.1 Perceptual hash and duplicate-image audit

1. Zauner, C. (2010). *Implementation and Benchmarking of Perceptual Image Hash Functions*. Master's thesis, University of Applied Sciences Upper Austria. [PDF](https://www.phash.org/docs/pubs/thesis_zauner.pdf) · [Archive copy](https://archive.org/details/thesis_zauner_Implementation_and_benchmarking_of_perceptual_image_hash_functions).
2. pHash reference implementation: [aetilius/pHash — GitHub](https://github.com/aetilius/pHash). Cite this only if the project actually uses or adapts code from this implementation; otherwise cite the algorithm background, not the code repository.

The repository's pHash thresholds and graph-clustering protocol are project-specific. Do not imply that Zauner's thesis prescribes the repository's Hamming threshold `<= 6`, HSV similarity threshold `>= 0.992`, or connected-component protocol.

### 2.2 Thresholding, color and optical preprocessing

3. Otsu, N. (1979). A Threshold Selection Method from Gray-Level Histograms. *IEEE Transactions on Systems, Man, and Cybernetics, 9*(1), 62–66. [DOI](https://doi.org/10.1109/TSMC.1979.4310076).
4. OpenCV. *Image Thresholding* (including Otsu thresholding). [Official tutorial](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html).
5. OpenCV. *Color spaces in OpenCV*. [Official overview](https://opencv.org/color-spaces-in-opencv/).
6. Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization. In P. S. Heckbert (Ed.), *Graphics Gems IV* (pp. 474–485). Morgan Kaufmann. [DOI](https://doi.org/10.1016/B978-0-12-336156-1.50061-6).
7. OpenCV. `cv::CLAHE` class reference. [Official API documentation](https://docs.opencv.org/4.x/d6/db6/classcv_1_1CLAHE.html).
8. OpenCV. *Morphological Transformations*. [Official tutorial](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html).
9. Donoho, D. L., & Johnstone, I. M. (1994). Ideal spatial adaptation by wavelet shrinkage. *Biometrika, 81*(3), 425–455. [DOI](https://doi.org/10.1093/biomet/81.3.425).
10. Leys, C., Ley, C., Klein, O., Bernard, P., & Licata, L. (2013). Detecting outliers: Do not use standard deviation around the mean, use absolute deviation around the median. *Journal of Experimental Social Psychology, 49*(4), 764–766. [DOI](https://doi.org/10.1016/j.jesp.2013.03.013).

**MAD note:** Cite Leys et al. for robust median-based deviation and Donoho & Johnstone for the broader robust-noise-estimation/wavelet-shrinkage background. The project's MAD estimate is calculated on a median-filter residual; it is not a direct implementation of Donoho–Johnstone wavelet shrinkage.

### 2.3 Handcrafted image features

11. Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 24*(7), 971–987. [DOI](https://doi.org/10.1109/TPAMI.2002.1017623).
12. Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. In *2005 IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR)* (Vol. 1, pp. 886–893). [DOI](https://doi.org/10.1109/CVPR.2005.177).

### 2.4 Feature scaling, PCA and leakage-resistant splitting

13. scikit-learn. `StratifiedGroupKFold`. [Official API](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html).
14. scikit-learn. *Cross-validation: evaluating estimator performance*. [Official guide](https://scikit-learn.org/stable/modules/cross_validation.html).
15. scikit-learn. `StandardScaler`. [Official API](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html).
16. scikit-learn. `PCA`. [Official API](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html).

These are software/API references rather than original research papers. Cite them to document the library behavior. The project's `BlockPCACompressor`, selection of HOG dimensions, RMS factor, and training-only fitting protocol are its own implementation choices and should be described from the source code.

### 2.5 Classifiers, calibration and selective routing

17. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning, 20*, 273–297. [DOI](https://doi.org/10.1007/BF00994018).
18. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. In *Proceedings of the 34th International Conference on Machine Learning* (PMLR 70, pp. 1321–1330). [PMLR paper](https://proceedings.mlr.press/v70/guo17a.html).
19. Geifman, Y., & El-Yaniv, R. (2017). Selective classification for deep neural networks. In *Advances in Neural Information Processing Systems 30*. [NeurIPS paper](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html).

Guo et al. is the standard temperature-scaling reference; their experiments focus on neural networks. In this repository the scalar temperature is applied to the Stage-1 classifier's logits, so describe it as an application of temperature scaling, not as a method developed by this project.

### 2.6 Domain shift, CORAL and shortcut learning

20. Sun, B., Feng, J., & Saenko, K. (2016). Return of frustratingly easy domain adaptation. In *Proceedings of the AAAI Conference on Artificial Intelligence, 30*(1). [DOI](https://doi.org/10.1609/AAAI.V30I1.10306).
21. Moreno-Torres, J. G., Raeder, T., Alaiz-Rodríguez, R., Chawla, N. V., & Herrera, F. (2012). A unifying view on dataset shift in classification. *Pattern Recognition, 45*(1), 521–530. [DOI](https://doi.org/10.1016/j.patcog.2011.06.019).
22. Geirhos, R., et al. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence, 2*, 665–673. [DOI](https://doi.org/10.1038/s42256-020-00257-z).

CORAL in Sun et al. is the background for the covariance-alignment concept. The repository's exact normalization, feature blocks, and evaluation protocol should be attributed to the repository implementation. Geirhos et al. provides the conceptual context for shortcut learning; it does not establish the repository's measured background-only accuracy.

### 2.7 Statistical evaluation

23. Efron, B., & Tibshirani, R. (1986). Bootstrap methods for standard errors, confidence intervals, and other measures of statistical accuracy. *Statistical Science, 1*(1), 54–75. [DOI](https://doi.org/10.1214/ss/1177013815).
24. McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika, 12*(2), 153–157. [DOI](https://doi.org/10.1007/BF02295996).

Use these for bootstrap confidence intervals and paired McNemar comparison background. State the repository's specific resampling unit, number of bootstrap replicates, and exact McNemar variant separately.

## 3. Related literature on mango leaf disease recognition

These papers may be useful for the Related Work section. They are not all sources of the project's algorithmic methods, and their reported metrics should not be compared directly unless dataset, class mapping, split protocol, and test population match.

1. Faye, D., Diop, I., & Dione, D. (2022). Mango diseases classification solutions using machine learning or deep learning: A review. *Journal of Computer and Communications, 10*, 16–28. [DOI](https://doi.org/10.4236/jcc.2022.1012002) · [Publisher page](https://www.scirp.org/journal/paperinformation?paperid=121856).
2. Rao, U. S., Swathi, R., Sanjana, V., Arpitha, L., Chandrasekhar, K., Chinmayi, & Naik, P. K. (2021). Deep learning precision farming: Grapes and mango leaf disease detection by transfer learning. *Global Transitions Proceedings, 2*(2), 535–544. [DOI](https://doi.org/10.1016/j.gltp.2021.08.002).
3. Prabu, M., & Chelliah, B. J. (2022). Mango leaf disease identification and classification using a CNN architecture optimized by crossover-based levy flight distribution algorithm. *Neural Computing and Applications, 34*(9), 7311–7324. [DOI](https://doi.org/10.1007/s00521-021-06726-9).
4. Thaseentaj, S., & Ilango, S. S. (2023). Deep convolutional neural networks for South Indian mango leaf disease detection and classification. *Computers, Materials & Continua, 77*(3), 3593–3618. [DOI](https://doi.org/10.32604/cmc.2023.042496).
5. Mahmud, B. U., Al Mamun, A., Hossen, M. J., Hong, G. Y., & Jahan, B. (2024). Light-Weight deep learning model for accelerating the classification of mango-leaf disease. *Emerging Science Journal, 8*(1), 28–42. [DOI](https://doi.org/10.28991/ESJ-2024-08-01-03).
6. Satao, S. A., & Maurya, S. R. (2026). XLeaf-Net: An explainable deep learning framework for mango leaf disease classification and severity assessment using Grad-CAM-based visual interpretation. *Future Technology, 5*(4), 246–256. [Publisher page](https://fupubco.com/futech/article/view/1156).
7. Rahman, M. A., Bhuiyan, M. T. A., Noori, F. M., Uddin, M. Z., & Masum, A. K. M. (2026). MangoLeafNet-XAI: An attention-enhanced deep learning architecture for accurate and interpretable mango leaf disease classification. *Frontiers in Plant Science, 17*, 1776537. [DOI](https://doi.org/10.3389/fpls.2026.1776537) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/41877980/) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13007606/).
8. Mishra, U., Pandey, A., Logeswari, G., & Tamilarasi, K. (2026). Deep learning-based disease detection in potato and mango leaves: A comparative study of CNN, AlexNet, ResNet, and EfficientNet. *Scientific Reports, 16*, 2788. Published online 24 December 2025; version of record 21 January 2026. [DOI](https://doi.org/10.1038/s41598-025-32607-5) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12823699/).

**Comparison warning:** for example, Mishra et al. use PlantVillage potato images and a Kaggle mango-leaf dataset, not the MLDID DOI listed in Section 1.2. XLeaf-Net uses MangoLeafBD but reports a different validation protocol. Do not present their scores as a like-for-like benchmark without documenting these differences.

## 4. References for the CNN baselines benchmarked by the repository

25. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*. [DOI](https://doi.org/10.1109/CVPR.2016.90).
26. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*. [DOI](https://doi.org/10.1109/CVPR.2018.00474).
27. Howard, A., et al. (2019). Searching for MobileNetV3. In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 1314–1324. [DOI](https://doi.org/10.1109/ICCV.2019.00140).

## 5. Official software documentation

- OpenCV color conversion / color-space concepts: [Color spaces in OpenCV](https://opencv.org/color-spaces-in-opencv/).
- OpenCV Otsu thresholding: [Image Thresholding](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html).
- OpenCV morphology: [Morphological Transformations](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html).
- OpenCV CLAHE API: [`cv::CLAHE`](https://docs.opencv.org/4.x/d6/db6/classcv_1_1CLAHE.html).
- scikit-learn split protocol: [`StratifiedGroupKFold`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html); [cross-validation guide](https://scikit-learn.org/stable/modules/cross_validation.html).
- scikit-learn scaling and reduction: [`StandardScaler`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html); [`PCA`](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html).
- scikit-learn classifiers: [`LogisticRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html); [`SVC`](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html); [`KNeighborsClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html); [`MLPClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html).

## 6. How to cite this repository itself

The repository contains [`CITATION.cff`](../CITATION.cff) as a software citation. Cite the code as software (`truong2026mangoedgeai` in [`paper/references.bib`](../paper/references.bib)), not as a journal article or arXiv preprint unless an actual paper/preprint has been deposited and has a public identifier.

## 7. Citation audit items — resolved in repository

All 12 audit items identified during bibliography verification have been resolved across the repository:

1. **MLDID provenance:** `README.md`, `docs/DATASET_PREPARATION.md`, `docs/EXPERIMENTAL_RESULTS_V5.md`, `learning-guide` Chapter 02, `scripts/generate_paper_assets.py`, and `paper/tables_latex/table7_external_validation_mldid.tex` updated to **Bangladesh** matching DOI `10.17632/jpwtpv2c4s.1`.
2. **License scope:** `README.md`, `CITATION.cff`, and `docs/DATASET_PREPARATION.md` explicitly separate the MIT code license from MangoLeafBD (`CC BY-NC 3.0`) and MLDID (`CC BY 4.0`).
3. **MLDID BibTeX contributors:** `paper/references.bib` (`rahman2024mldid`) replaces the placeholder with the named contributors on the Mendeley record.
4. **Separate MangoLeafBD entries:** `paper/references.bib` provides both `ali2022mangoleafbd` (`10.17632/hxsnvwty3r.1`) and `ahmed2023mangoleafbd` (`10.1016/j.dib.2023.108941`).
5. **`multicrop2025gapbn` misattribution:** Replaced in `paper/references.bib` by `mishra2026potatomangocomparison` (*Scientific Reports* 16, 2788, DOI `10.1038/s41598-025-32607-5`, PMCID `PMC12823699`).
6. **`xleafnet2026` misattribution:** Fixed in `paper/references.bib` (`satao2026xleafnet`) with Shweta Amar Satao and Swati R. Maurya (*Future Technology* 5(4), 246–256, 2026).
7. **Unverified entries removed:** `wortmann2025wornn` and `mehdi2025mobilenetv2` removed from `paper/references.bib` and `Table 8`.
8. **`donoho1994ideal` typo & MAD citation:** Fixed author name to `Johnstone, Iain M.` and added `leys2013mad`.
9. **`sun2016coral` DOI:** Added `10.1609/AAAI.V30I1.10306`.
10. **Table 8 synchronized:** `results/tables/Table8_Published_Literature_Comparison.csv`, `paper/tables_latex/table8_literature_comparison.tex`, and `README.md` §9 aligned using verified peer-reviewed literature without unproven leakage labels or misclassified dataset papers.
11. **`99.34%` in-domain 5C label:** Removed from the external MLDID column in `Table 8` (`results/tables/Table8_Published_Literature_Comparison.csv` & `paper/tables_latex/table8_literature_comparison.tex`).
12. **Repository self-citation:** Replaced the unminted `arXiv preprint` BibTeX block in `README.md` §11 with the software citation `truong2026mangoedgeai` synchronized with `CITATION.cff`.
