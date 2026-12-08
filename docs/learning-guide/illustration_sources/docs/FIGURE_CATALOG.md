# Figure catalogue (20 figures × 2 languages)

Generated from `tools/catalog.py`. All figures are 1,800 px wide PNGs (rendered from `src_html/*.html`).
Column **Numbers** says whether the figure prints values taken from `Table*.csv` snapshots (then an alternative render exists in `figures_alt_v8_rerun/`).

| ID | File | Learning-guide chapter | Replaces | Numbers | Source data / code |
|---|---|---|---|---|---|
| F01 | `F01_pipeline_one_image.png` | 01 | `01_architecture.svg` | snapshot | Table 4, Table 6; code: preprocessing, features, models |
| F02 | `F02_scope_is_and_is_not.png` | 01 | — (new) | snapshot | Learning-guide README terminology policy; Table 6 (RSS) |
| F03 | `F03_phash_hsv_same_leaf.png` | 02 | — (new) | static / computed | Real repo code on synthetic leaves (audit.compute_phash_and_hsv_signature) |
| F04 | `F04_specimen_graph_groups.png` | 02 | — (new) | snapshot | Table 1; toy graph |
| F05 | `F05_split_protocol_group_kfold.png` | 02 | `02_audit_split.svg` | static / computed | results/manifests/manifest_MANGO_audited.csv (fold sizes); Table 1 (39.0% / 0.0%) |
| F06 | `F06_roi_segmentation_steps.png` | 03 | — (new) | static / computed | Real repo code on a synthetic leaf (preprocessing.segment_plant_organ_roi) |
| F07 | `F07_quality_gates_three.png` | 03 | `03_quality_gates.svg` | snapshot | Table 5; real repo code on synthetic leaves |
| F08 | `F08_seven_branches_ledger.png` | 04 | `04_feature_dimensions.svg` | static / computed | config.FEATURE_BRANCH_DIMS; features.py |
| F09 | `F09_lbp_texture_walkthrough.png` | 04 | — (new) | static / computed | features._lbp_code, _LBP_RIU2_LUT, fast_vectorized_lbp_28d |
| F10 | `F10_hog_edges_walkthrough.png` | 04 | — (new) | static / computed | features.compute_hog_128 |
| F11 | `F11_spatial_quality_features.png` | 04 | — (new) | static / computed | features.py (5-Patch, MGCT, quality q) |
| F12 | `F12_block_pca_balance.png` | 05 | — (new) | snapshot | Table 3; models.BlockPCACompressor |
| F13 | `F13_temperature_scaling_ece.png` | 05 | — (new) | snapshot | Table 4 (ECE); models.fit_and_calibrate, compute_ece_and_aurc |
| F14 | `F14_confidence_gate_walkthrough.png` | 05 | `05_two_stage_gate.svg` | snapshot | Table 4; models._predict_from_scaled |
| F15 | `F15_metrics_and_tests_primer.png` | 06 | — (new) | static / computed | evaluation.bootstrap_macro_f1_ci, mcnemar_exact_pvalue; models.compute_ece_and_aurc (toy numbers) |
| F16 | `F16_canonical_pose_pca.png` | 06 | — (new) | static / computed | Real repo code on synthetic leaves (preprocessing.canonicalize_leaf_organ_image) |
| F17 | `F17_domain_shift_coral.png` | 06 | `06_domain_shift.svg` | snapshot | Table 7 |
| F18 | `F18_edge_tradeoff_table.png` | 06 | — (new) | snapshot | Table 6, Table 7 |
| F19 | `F19_evidence_map_tables.png` | 06 | — (new) | snapshot | Tables 1–7 |
| F20 | `F20_code_map_modules.png` | 07 | — (new) | static / computed | notebooks/README.md mapping; function names in src/mango_edge_cv |

## Titles, captions and alt text

### F01 — Pipeline: from a leaf photo to a disease label  /  Pipeline: từ ảnh lá đến nhãn bệnh

- **EN caption:** Figure 1. One image through the system: standardise → leaf ROI + 3 quality gates → 7 feature branches (2,003 D) → Block-PCA (303 D) → Stage 1 → confidence gate → Stage 2 (if needed).
- **VI caption:** Hình 1. Một ảnh đi qua hệ thống: chuẩn hóa → tách lá + 3 cổng chất lượng → 7 nhánh đặc trưng (2,003 D) → Block-PCA (303 D) → Stage 1 → cổng tin cậy → Stage 2 (nếu cần).
- **EN alt:** Seven-step diagram from a mango-leaf photo to a disease label with data shapes at each step.
- **VI alt:** Sơ đồ bảy bước từ ảnh lá xoài đến nhãn bệnh, kèm kích thước dữ liệu ở từng bước.
- **Primary placement:** `docs/learning-guide/vi/01_BAI_TOAN_VA_KIEN_TRUC.md` and `docs/learning-guide/en/01_PROBLEM_AND_ARCHITECTURE.md`; also: Root README (hero image of the 'Visual guide' section)

### F02 — What this project is — and is not  /  Dự án này là gì — và không phải là gì

- **EN caption:** Figure 2. Seven 'is / is not' statement pairs for precise wording during the defense.
- **VI caption:** Hình 2. Bảy cặp phát biểu 'là / không phải' giúp dùng từ chính xác khi thuyết minh.
- **EN alt:** Two-column table contrasting what the project is and is not.
- **VI alt:** Bảng hai cột đối chiếu những điều dự án là và không phải.
- **Primary placement:** `docs/learning-guide/vi/01_BAI_TOAN_VA_KIEN_TRUC.md` and `docs/learning-guide/en/01_PROBLEM_AND_ARCHITECTURE.md`

### F03 — How the machine spots 'the same leaf': pHash + HSV  /  Làm sao máy nhận ra 'cùng một chiếc lá': pHash + HSV

- **EN caption:** Figure 3. 64-bit pHash (Hamming distance ≤ 6) and HSV colour histogram (cosine ≥ 0.992); the OR rule links two images if either passes.
- **VI caption:** Hình 3. pHash 64 bit (khoảng cách Hamming ≤ 6) và histogram màu HSV (cosine ≥ 0.992); luật OR nối hai ảnh nếu một trong hai đạt ngưỡng.
- **EN alt:** Steps of pHash and the HSV histogram with a table comparing five variants of one leaf.
- **VI alt:** Các bước tạo pHash và histogram HSV, kèm bảng so sánh năm biến thể của một chiếc lá.
- **Primary placement:** `docs/learning-guide/vi/02_DU_LIEU_AUDIT_VA_CHIA_TAP.md` and `docs/learning-guide/en/02_DATA_AUDIT_AND_SPLITTING.md`; also: docs/DATASET_PREPARATION.md (specimen audit section)

### F04 — From image pairs to specimen groups  /  Từ cặp ảnh tới nhóm mẫu vật

- **EN caption:** Figure 4. Graph of similar images → connected components = specimen groups; real data: 4,000 images collapse to 2,554 groups (Table 1).
- **VI caption:** Hình 4. Đồ thị ảnh giống nhau → thành phần liên thông = nhóm specimen; dữ liệu thật: 4,000 ảnh còn 2,554 nhóm (Table 1).
- **EN alt:** Toy graph with DFS and a bar chart of real group counts per disease class.
- **VI alt:** Đồ thị giả lập với DFS và biểu đồ thanh số nhóm thật theo từng lớp bệnh.
- **Primary placement:** `docs/learning-guide/vi/02_DU_LIEU_AUDIT_VA_CHIA_TAP.md` and `docs/learning-guide/en/02_DATA_AUDIT_AND_SPLITTING.md`

### F05 — Splitting by specimen group  /  Chia dữ liệu theo nhóm specimen

- **EN caption:** Figure 5. Random split leaks (39.0%); StratifiedGroupKFold keeps each group in one split (0.0%); plus a table of which component learns from which split.
- **VI caption:** Hình 5. Random split gây rò rỉ (39.0%); StratifiedGroupKFold giữ mỗi nhóm trong một tập (0.0%); và bảng 'ai học từ tập nào'.
- **EN alt:** Random vs group split, the five fold sizes, and which component is fitted on which split.
- **VI alt:** So sánh random split và group split, kích thước năm fold, và bảng thành phần nào fit trên tập nào.
- **Primary placement:** `docs/learning-guide/vi/02_DU_LIEU_AUDIT_VA_CHIA_TAP.md` and `docs/learning-guide/en/02_DATA_AUDIT_AND_SPLITTING.md`; also: docs/DATASET_PREPARATION.md

### F06 — Separating the leaf from the background  /  Tách lá khỏi nền — từng bước

- **EN caption:** Figure 6. Salience 0.60·S + 1.25·Chroma → Otsu threshold → studio-background removal → closing/opening → largest connected component.
- **VI caption:** Hình 6. Điểm nổi bật 0.60·S + 1.25·Chroma → ngưỡng Otsu → loại nền studio → closing/opening → thành phần liên thông lớn nhất.
- **EN alt:** Intermediate maps of the leaf-segmentation algorithm and a 9×9 morphology illustration.
- **VI alt:** Các bản đồ trung gian của thuật toán tách lá và minh họa phép hình thái trên lưới 9×9.
- **Primary placement:** `docs/learning-guide/vi/03_XU_LY_ANH_VA_QUALITY_GATE.md` and `docs/learning-guide/en/03_IMAGE_PREPROCESSING_AND_QUALITY_GATES.md`; also: docs/METHODOLOGY_AND_MATH.md (ROI section)

### F07 — Three image-quality gates  /  Ba cổng chất lượng ảnh

- **EN caption:** Figure 7. Noise (MAD, thresholds 5.5/10), glare (V>238 & S<38, 0.3–22%), contrast (std L*<38 or P95−P5<132) — check first, process later.
- **VI caption:** Hình 7. Nhiễu (MAD, ngưỡng 5.5/10), lóa (V>238 & S<38, 0.3–22%), tương phản (std L*<38 hoặc P95−P5<132) — kiểm tra trước, xử lý sau.
- **EN alt:** Three quality gates with worked numbers, real code outputs and the Table 5 chart.
- **VI alt:** Ba cổng chất lượng với ví dụ số, kết quả thật của code và biểu đồ Table 5.
- **Primary placement:** `docs/learning-guide/vi/03_XU_LY_ANH_VA_QUALITY_GATE.md` and `docs/learning-guide/en/03_IMAGE_PREPROCESSING_AND_QUALITY_GATES.md`; also: docs/METHODOLOGY_AND_MATH.md (quality gate section)

### F08 — Seven feature branches → 2,003 dimensions  /  Bảy nhánh đặc trưng → 2,003 chiều

- **EN caption:** Figure 8. Dimension ledger: 52+57+28+45+7+50 = 239; plus HOG 1,764 = 2,003.
- **VI caption:** Hình 8. Sổ cái chiều: 52+57+28+45+7+50 = 239; cộng HOG 1,764 = 2,003.
- **EN alt:** Table of the seven branches with small visuals and a proportion bar for 2,003 dimensions.
- **VI alt:** Bảng bảy nhánh với hình minh họa nhỏ và thanh tỷ lệ cho 2,003 chiều.
- **Primary placement:** `docs/learning-guide/vi/04_TRICH_XUAT_DAC_TRUNG.md` and `docs/learning-guide/en/04_FEATURE_EXTRACTION.md`; also: Root README (feature extraction section)

### F09 — LBP: reading texture by comparing neighbours  /  LBP: đọc kết cấu bằng cách so sánh hàng xóm

- **EN caption:** Figure 9. 3×3 patch → 8-bit code → riu2 reduction to 10 bins → 28-dimensional histogram (10+10+8).
- **VI caption:** Hình 9. Vùng 3×3 → mã 8 bit → rút gọn riu2 còn 10 nhóm → histogram 28 chiều (10+10+8).
- **EN alt:** LBP worked example on a 3×3 patch, a real LBP map and the 28-dimension composition.
- **VI alt:** Ví dụ tính LBP trên vùng 3×3, bản đồ LBP thật và cấu thành 28 chiều.
- **Primary placement:** `docs/learning-guide/vi/04_TRICH_XUAT_DAC_TRUNG.md` and `docs/learning-guide/en/04_FEATURE_EXTRACTION.md`

### F10 — HOG: describing edge directions  /  HOG: mô tả hướng của đường biên

- **EN caption:** Figure 10. Sobel → 9-orientation voting → 16×16 cells → 2×2 blocks (49 blocks × 36 = 1,764) → L2-Hys.
- **VI caption:** Hình 10. Sobel → bỏ phiếu 9 hướng → ô 16×16 → khối 2×2 (49 khối × 36 = 1,764) → L2-Hys.
- **EN alt:** HOG steps with a 3×3 Sobel example, real orientation sticks per cell and an L2-Hys example.
- **VI alt:** Các bước HOG với ví dụ Sobel 3×3, que hướng thật trên mỗi ô và ví dụ chuẩn hóa L2-Hys.
- **Primary placement:** `docs/learning-guide/vi/04_TRICH_XUAT_DAC_TRUNG.md` and `docs/learning-guide/en/04_FEATURE_EXTRACTION.md`; also: docs/METHODOLOGY_AND_MATH.md (HOG section)

### F11 — Position, colour-edge and quality features  /  Đặc trưng theo vị trí, màu-cạnh và chất lượng

- **EN caption:** Figure 11. 5-Patch (5×9 = 45 D), MGCT (5×10 = 50 D), quality vector q (7 D) and how HSV/LAB reach their dimensions.
- **VI caption:** Hình 11. 5-Patch (5×9 = 45 D), MGCT (5×10 = 50 D), vector chất lượng q (7 D) và cách đếm chiều của HSV/LAB.
- **EN alt:** 5-Patch and MGCT regions on the 128×128 image and a table of the seven quality values.
- **VI alt:** Vị trí các vùng 5-Patch và MGCT trên ảnh 128×128, bảng bảy giá trị chất lượng.
- **Primary placement:** `docs/learning-guide/vi/04_TRICH_XUAT_DAC_TRUNG.md` and `docs/learning-guide/en/04_FEATURE_EXTRACTION.md`

### F12 — Block-PCA: 2,003 → 303 dimensions  /  Block-PCA: 2,003 → 303 chiều

- **EN caption:** Figure 12. HOG holds 88% of dimensions; compress it alone 1,764 → 64 and balance energy with factor 0.45; ablation evidence M2/M4/M9/M10.
- **VI caption:** Hình 12. HOG chiếm 88% số chiều; nén riêng 1,764 → 64, cân năng lượng bằng hệ số 0.45; bằng chứng ablation M2/M4/M9/M10.
- **EN alt:** Energy bars, Block-PCA flow, PCA intuition and the ablation chart.
- **VI alt:** Thanh năng lượng, sơ đồ Block-PCA, trực giác PCA và biểu đồ ablation.
- **Primary placement:** `docs/learning-guide/vi/05_GIAM_CHIEU_VA_PHAN_LOAI.md` and `docs/learning-guide/en/05_DIMENSION_REDUCTION_AND_CLASSIFICATION.md`; also: Root README (Pillar III)

### F13 — Temperature scaling and ECE  /  Temperature scaling và ECE

- **EN caption:** Figure 13. Temperature T sharpens/softens probabilities (never the label); T* minimises NLL on Validation; ECE measures how well confidence matches accuracy.
- **VI caption:** Hình 13. Nhiệt độ T làm xác suất sắc/mềm hơn (không đổi nhãn); T* chọn bằng cực tiểu NLL trên Validation; ECE đo độ khớp giữa confidence và độ đúng.
- **EN alt:** Softmax-with-temperature example, NLL curve, a toy ECE table and the real ECE values.
- **VI alt:** Ví dụ softmax theo nhiệt độ, đường NLL, bảng ECE giả lập và ECE thật.
- **Primary placement:** `docs/learning-guide/vi/05_GIAM_CHIEU_VA_PHAN_LOAI.md` and `docs/learning-guide/en/05_DIMENSION_REDUCTION_AND_CLASSIFICATION.md`

### F14 — How the confidence gate works  /  Cổng tin cậy hoạt động thế nào

- **EN caption:** Figure 14. τ = 0.65: confident images take the fast path; borderline ones go to Stage 2 (0.30·P₁ + 0.70·P₂); the τ trade-off from Table 4.
- **VI caption:** Hình 14. τ = 0.65: ảnh tự tin đi đường nhanh; ảnh lưỡng lự sang Stage 2 (0.30·P₁ + 0.70·P₂); đánh đổi τ từ Table 4.
- **EN alt:** Three example images, a Stage-2 calculation table and the threshold trade-off chart.
- **VI alt:** Ba ví dụ ảnh, bảng tính Stage 2 và đồ thị đánh đổi ngưỡng.
- **Primary placement:** `docs/learning-guide/vi/05_GIAM_CHIEU_VA_PHAN_LOAI.md` and `docs/learning-guide/en/05_DIMENSION_REDUCTION_AND_CLASSIFICATION.md`; also: Root README (Pillar IV)

### F15 — Metrics and tests  /  Các chỉ số và kiểm định

- **EN caption:** Figure 15. Accuracy/Precision/Recall/Macro-F1, bootstrap CI, McNemar and AURC — one toy example each (teaching numbers).
- **VI caption:** Hình 15. Accuracy/Precision/Recall/Macro-F1, bootstrap CI, McNemar và AURC — mỗi thứ một ví dụ nhỏ (số giả lập).
- **EN alt:** Four toy examples of metrics and statistical tests.
- **VI alt:** Bốn ví dụ giả lập về chỉ số và kiểm định thống kê.
- **Primary placement:** `docs/learning-guide/vi/06_THUC_NGHIEM_METRICS_VA_DOMAIN_SHIFT.md` and `docs/learning-guide/en/06_EXPERIMENTS_METRICS_AND_DOMAIN_SHIFT.md`

### F16 — Canonical Leaf Pose  /  Canonical Leaf Pose

- **EN caption:** Figure 16. PCA on the leaf’s pixel coordinates → rotate the long axis to horizontal; note a PCA axis has no direction, so the tip can end up left or right.
- **VI caption:** Hình 16. PCA trên toạ độ pixel của lá → xoay trục dài về nằm ngang; lưu ý trục PCA không có chiều nên đầu nhọn có thể ở trái hoặc phải.
- **EN alt:** Leaf at three angles, principal axis, normalised result and the 7 algorithm steps.
- **VI alt:** Lá ở ba góc, trục chính, kết quả chuẩn hóa và 7 bước thuật toán.
- **Primary placement:** `docs/learning-guide/vi/06_THUC_NGHIEM_METRICS_VA_DOMAIN_SHIFT.md` and `docs/learning-guide/en/06_EXPERIMENTS_METRICS_AND_DOMAIN_SHIFT.md`

### F17 — From studio to field  /  Từ studio đến ngoài vườn

- **EN caption:** Figure 17. In-domain ≈ 99% but MLDID only ≈ 31–43% (chance = 20%); CORAL is unsupervised transductive adaptation, not zero-shot.
- **VI caption:** Hình 17. Nội miền ≈ 99% nhưng MLDID chỉ ≈ 31–43% (ngẫu nhiên = 20%); CORAL là thích nghi không giám sát transductive, không phải zero-shot.
- **EN alt:** Table 7 chart with the chance level, a protocol-naming table and CORAL intuition.
- **VI alt:** Biểu đồ Table 7 có mức ngẫu nhiên, bảng gọi tên giao thức và trực giác CORAL.
- **Primary placement:** `docs/learning-guide/vi/06_THUC_NGHIEM_METRICS_VA_DOMAIN_SHIFT.md` and `docs/learning-guide/en/06_EXPERIMENTS_METRICS_AND_DOMAIN_SHIFT.md`; also: Root README (external generalisation)

### F18 — Edge-AI trade-offs  /  Đánh đổi Edge AI

- **EN caption:** Figure 18. Latency, file size, in-domain and MLDID accuracy of the proposed pipeline versus three CNNs; 'model file' kept distinct from 'process RAM'.
- **VI caption:** Hình 18. Độ trễ, dung lượng file, accuracy nội miền và MLDID của pipeline đề xuất so với ba CNN; tách rõ 'file model' và 'RAM tiến trình'.
- **EN alt:** Comparison table with inline bars and a note on file size versus RAM.
- **VI alt:** Bảng so sánh có thanh trực quan và ghi chú về dung lượng so với RAM.
- **Primary placement:** `docs/learning-guide/vi/06_THUC_NGHIEM_METRICS_VA_DOMAIN_SHIFT.md` and `docs/learning-guide/en/06_EXPERIMENTS_METRICS_AND_DOMAIN_SHIFT.md`

### F19 — Evidence map  /  Bản đồ bằng chứng

- **EN caption:** Figure 19. What each results table supports and what it does not show (last column needs author confirmation).
- **VI caption:** Hình 19. Mỗi bảng kết quả chứng minh điều gì và không chứng minh điều gì (cột cuối cần tác giả xác nhận).
- **EN alt:** Seven-row table linking question, key result, what it supports and its limit.
- **VI alt:** Bảng bảy hàng nối câu hỏi, kết quả chính, điều được hỗ trợ và giới hạn.
- **Primary placement:** `docs/learning-guide/vi/06_THUC_NGHIEM_METRICS_VA_DOMAIN_SHIFT.md` and `docs/learning-guide/en/06_EXPERIMENTS_METRICS_AND_DOMAIN_SHIFT.md`

### F20 — Code map  /  Bản đồ mã nguồn

- **EN caption:** Figure 20. Module → function → notebook v5 section → figure/table, plus a defense question → file lookup.
- **VI caption:** Hình 20. Module → hàm → mục notebook v5 → hình/bảng, kèm bảng câu hỏi vấn đáp → file.
- **EN alt:** Module table, data flow and a defense question lookup.
- **VI alt:** Bảng module, luồng dữ liệu và bảng tra câu hỏi vấn đáp.
- **Primary placement:** `docs/learning-guide/vi/07_BAN_DO_CODE_CAU_HOI_VA_GIOI_HAN.md` and `docs/learning-guide/en/07_CODE_MAP_FAQ_AND_LIMITATIONS.md`; also: Root README (repository structure)
