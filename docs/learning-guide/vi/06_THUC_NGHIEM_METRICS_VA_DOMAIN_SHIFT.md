# 06. Thực nghiệm, Chỉ số Đánh giá và Domain Shift

## 1. Các chỉ số đánh giá và kiểm định thống kê

Trong bài toán phân loại nhiều lớp có kích thước fold không đều sau khi chia theo nhóm, em không chỉ báo cáo **Accuracy** mà dùng thêm **Macro-Precision**, **Macro-Recall**, **Macro-F1** (tính trung bình đều trên các lớp), **Bootstrap 95% CI** (`1,000` lần lấy mẫu lại có hoàn lại trên tập test), kiểm định nhị thức chính xác **McNemar** (so sánh số ca đúng/sai bất đồng giữa hai mô hình trên cùng tập test) và **AURC** (Area Under the Risk–Coverage Curve — càng nhỏ càng tốt khi chọn lọc theo độ tự tin). Các hàm này được em cài đặt trong [`evaluation.py`](../../../src/mango_edge_cv/evaluation.py) và [`models.py`](../../../src/mango_edge_cv/models.py).

<!-- BEGIN illustration F15 -->
![Bốn ví dụ giả lập về chỉ số và kiểm định thống kê.](../assets/vi/F15_metrics_and_tests_primer.png)

*Hình 15. Accuracy/Precision/Recall/Macro-F1, bootstrap CI, McNemar và AURC — mỗi thứ một ví dụ nhỏ (số giả lập).*
<!-- END illustration F15 -->

## 2. Chuẩn hóa tư thế lá (Canonical Leaf Pose) trước khi kiểm thử ngoài miền

Ảnh trong `MangoLeafBD` thường được đặt ngay ngắn trong studio, còn ảnh thực địa `MLDID` (`512×512`) có lá xoay chéo, dựng đứng hoặc lộn ngược. Trước khi trích xuất đặc trưng ngoài miền, hàm `canonicalize_leaf_organ_image` ([`preprocessing.py`](../../../src/mango_edge_cv/preprocessing.py)) tính ma trận hiệp phương sai tọa độ pixel `(x, y)` bên trong mặt nạ lá `M_fg`, tìm góc trục chính `θ` bằng PCA không gian, xoay ảnh `-θ` để đưa gân chính về phương ngang, cắt sát khung lá (lề `6%`) trên nền xám `[232, 232, 232]` và kéo giãn phân vị độ sáng tiền cảnh `[P5, P95] → [18, 238]`.

**Lưu ý thực hành:** Trục eigenvector của PCA chỉ xác định phương chứ không có chiều định hướng, nên đầu nhọn của lá sau chuẩn hóa có thể quay sang **trái hoặc phải** (bất định 180°). Vì các nhánh 5-Patch và MGCT phụ thuộc vị trí trái/phải, cần lưu ý hiện tượng lật 180° này khi phân tích độ chính xác trên `MLDID`.

<!-- BEGIN illustration F16 -->
![Lá ở ba góc, trục chính, kết quả chuẩn hóa và 7 bước thuật toán.](../assets/vi/F16_canonical_pose_pca.png)

*Hình 16. PCA trên toạ độ pixel của lá → xoay trục dài về nằm ngang; lưu ý trục PCA không có chiều nên đầu nhọn có thể ở trái hoặc phải.*
<!-- END illustration F16 -->

## 3. Từ studio đến ngoài vườn: Đánh giá ngoài miền trên `MLDID` (`Table 7`)

`Table 7` đánh giá trên **5 lớp chung** (`Anthracnose`, `Bacterial_Canker`, `Die_Back`, `Gall_Midge`, `Healthy`, nên mức đoán ngẫu nhiên là `20%`; đây là thực nghiệm 5 lớp, tách biệt với thực nghiệm 8 lớp ở `Table 3`/`Table 4`):

- **Nội miền 5 lớp (`MangoLeafBD`, `N = 455`):** `99.34%` (góc nhìn gốc) và `96.04%` (Canonical Pose, bộ `v5_locked`).
- **Ngoài miền `MLDID` (`N = 3,000`, zero-shot chưa căn chỉnh):** `31.27%` Accuracy (`0.2886` Macro-F1).
- **Ngoài miền `MLDID` (`N = 3,000`, zero-shot + Canonical Pose):** tăng lên `42.63%` Accuracy (`0.4395` Macro-F1, `+11.36%` so với chưa căn chỉnh). Đây là đánh giá **zero-shot cross-dataset** (mô hình không dùng bất kỳ dữ liệu hay nhãn nào của `MLDID` khi huấn luyện).
- **Ngoài miền `MLDID` + Block-CORAL (`31.43%`):** CORAL là **thích nghi miền không giám sát dạng transductive** (dùng đặc trưng không nhãn của cả tập đích `MLDID` để khớp phân vị và hiệp phương sai), hoàn toàn không phải zero-shot, và trong bài toán này bị suy giảm từ `42.63%` xuống `31.43%` vì nền ngoài vườn phá vỡ giả định đồng biến tuyến tính toàn cục.

<!-- BEGIN illustration F17 -->
![Biểu đồ Table 7 có mức ngẫu nhiên, bảng gọi tên giao thức và trực giác CORAL.](../assets/vi/F17_domain_shift_coral.png)

*Hình 17. Nội miền ≈ 99% nhưng MLDID chỉ ≈ 31–43% (ngẫu nhiên = 20%); CORAL là thích nghi không giám sát transductive, không phải zero-shot.*
<!-- replaces ../assets/vi/06_domain_shift.svg (keep or remove the old reference) -->
<!-- END illustration F17 -->

## 4. Đánh đổi Edge AI: Độ trễ CPU đơn nhân và dung lượng (`Table 6`, `v5_locked`)

Trong `Table 6` (chạy CPU đơn nhân với `OMP_NUM_THREADS=1`), theo bộ số liệu chính thức `v5_locked` của repository:
- **Stage 1 (`M10`):** `21.58 ms` (`46.3 FPS`), file model `0.47 MB` (`480.2 KB`), RAM tiến trình `1,859 MB` RSS.
- **Two-Stage Gated (`τ = 0.65`):** `21.74 ms` (`46.0 FPS`), file model `4.08 MB`.
- **Các CNN đối chứng:** `MobileNetV3-Small` (`48.70 ms`, `9.80 MB`), `MobileNetV2` (`56.42 ms`, `13.60 MB`), `ResNet50` (`272.04 ms`, `97.80 MB`).

**Hai điểm quan trọng em muốn làm rõ khi đọc bảng này:**
1. Cần tách bạch **dung lượng file model trên đĩa** (`480.2 KB` / `4.08 MB`) với **RAM tiến trình khi chạy** (`~1.86 GB` RSS — do runtime Python/OpenCV/scikit-learn), tuyệt đối không đánh đồng `480.2 KB` là mức RAM tiêu thụ.
2. Em sử dụng `v5_locked` làm bộ số liệu chuẩn xuyên suốt repo; bản chạy lại lưu trữ `v8_rerun` (nơi `MobileNetV3-Small` đạt `16.69 ms`, nhanh hơn `27.66 ms` của pipeline đề xuất) được ghi lại minh bạch tại [`../../KNOWN_ISSUES.md`](../../KNOWN_ISSUES.md).

<!-- BEGIN illustration F18 -->
![Bảng so sánh có thanh trực quan và ghi chú về dung lượng so với RAM.](../assets/vi/F18_edge_tradeoff_table.png)

*Hình 18. Độ trễ, dung lượng file, accuracy nội miền và MLDID của pipeline đề xuất so với ba CNN; tách rõ 'file model' và 'RAM tiến trình'.*
<!-- END illustration F18 -->

## 5. Bản đồ bằng chứng tổng hợp (`Table 1`–`Table 7`)

Hình dưới đây tổng hợp mỗi bảng kết quả trong [`results/tables/`](../../../results/tables/) chứng minh được điều gì và **không** chứng minh điều gì, giúp người đọc nắm đúng phạm vi kết luận của từng thí nghiệm.

<!-- BEGIN illustration F19 -->
![Bảng bảy hàng nối câu hỏi, kết quả chính, điều được hỗ trợ và giới hạn.](../assets/vi/F19_evidence_map_tables.png)

*Hình 19. Mỗi bảng kết quả chứng minh điều gì và không chứng minh điều gì.*
<!-- END illustration F19 -->
