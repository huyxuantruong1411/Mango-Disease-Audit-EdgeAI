# 07. Bản đồ Mã nguồn, Giải đáp Thường gặp (FAQ) và Giới hạn Hệ thống

## 1. Bản đồ từ khái niệm đến code và notebook

Theo [`notebooks/README.md`](../../../notebooks/README.md), [`notebooks/Agri_EdgeAI_Mango_Research_fixed_v5.ipynb`](../../../notebooks/Agri_EdgeAI_Mango_Research_fixed_v5.ipynb) là tài liệu thực nghiệm gốc, còn [`src/mango_edge_cv/`](../../../src/mango_edge_cv/) là gói Python mô-đun hóa đi kèm mà em tách ra để tái sử dụng và kiểm thử:

| Giai đoạn / Khái niệm | Module & Hàm chính trong `src/mango_edge_cv/` | Mục trong notebook `v5` | Bảng / Artifact tạo ra |
|---|---|---|---|
| Cấu hình hằng số, SEED | [`config.py`](../../../src/mango_edge_cv/config.py) (`FEATURE_BRANCH_DIMS`, `SEED = 20261022`) | Sections 1–3 | [`configs/mango_v5_default.yaml`](../../../configs/mango_v5_default.yaml) |
| Kiểm toán mẫu vật & 5-View shortcut | [`audit.py`](../../../src/mango_edge_cv/audit.py) (`build_audited_manifest`, `run_background_shortcut_audit`) | Sections 4–6 | `Table 1`, `Table 2`, [`manifest_MANGO_audited.csv`](../../../results/manifests/manifest_MANGO_audited.csv) |
| Tách ROI, 3 cổng chất lượng, Canonical Pose | [`preprocessing.py`](../../../src/mango_edge_cv/preprocessing.py) (`segment_plant_organ_roi`, `apply_adaptive_quality_preprocessing`, `canonicalize_leaf_organ_image`) | Sections 7–8 | `Fig05`, `Fig06`, `Fig14` |
| 7 nhánh đặc trưng (`2,003` D) & Shared Sobel | [`features.py`](../../../src/mango_edge_cv/features.py) (`extract_fast_all_branches`, `compute_hog_128`) | Section 9 | `Fig07`, `Fig07b` |
| Block-PCA, Temperature Scaling, Gate 2 giai đoạn, CORAL | [`models.py`](../../../src/mango_edge_cv/models.py) (`BlockPCACompressor`, `CalibratedConfidenceGatedSystem`, `coral_align_features`) | Sections 10–11 | `Table 3`, `Table 4`, [`results/models/*.joblib`](../../../results/models/) |
| Ablation, Robustness, CPU Benchmark, MLDID | [`evaluation.py`](../../../src/mango_edge_cv/evaluation.py) (`bootstrap_macro_f1_ci`, `mcnemar_exact_pvalue`) | Sections 12–14 | `Table 5`, `Table 6`, `Table 7` |
| Vẽ biểu đồ & EDA | [`visualization.py`](../../../src/mango_edge_cv/visualization.py), [`eda.py`](../../../src/mango_edge_cv/eda.py) | Sections 15–17 | [`results/figures/`](../../../results/figures/), [`results/eda/`](../../../results/eda/) |

<!-- BEGIN illustration F20 -->
![Bảng module, luồng dữ liệu và bảng tra câu hỏi thường gặp.](../assets/vi/F20_code_map_modules.png)

*Hình 20. Module → hàm → mục notebook v5 → hình/bảng, kèm bảng tra câu hỏi thường gặp → file.*
<!-- END illustration F20 -->

## 2. Lưu ý khi dùng các script tiện ích trong `scripts/`

- [`scripts/verify_locked_results.py`](../../../scripts/verify_locked_results.py): thực hiện `57` phép kiểm tra các giá trị chốt sẵn trên các file CSV `results/tables/Table1..7.csv` và `manifest_MANGO_audited.csv`; **không phải** chạy lại toàn bộ pipeline từ ảnh gốc.
- [`scripts/predict_single_image.py`](../../../scripts/predict_single_image.py): nếu không nạp được file `.joblib` đã huấn luyện, script tự tạo mô hình demo dự phòng trên vector đặc trưng Gaussian giả lập — không dùng kết quả fallback này cho phân loại bệnh thật. Ngoài ra, cờ `--canonical-pose` chỉ xoay ảnh đầu vào trước khi đưa qua model tiêu chuẩn (vốn train trên góc nhìn gốc), khác với mô hình Canonical-Pose huấn luyện riêng trong `Table 7`.
- [`scripts/run_full_pipeline.py`](../../../scripts/run_full_pipeline.py): ở nhánh chạy từ ảnh raw (`--mango-root`), lời gọi `build_audited_manifest` truyền `MANGO_MAIN_CLASSES` vào tham số `track_name` và dùng giá trị trả về như DataFrame (trong khi `audit.py` trả về bộ 3 phần tử `(df, class_names, audit_df)`), đồng thời tham số `--mldid-root` chưa được xử lý trong `main()`. Chi tiết được ghi lại ở [`../../KNOWN_ISSUES.md`](../../KNOWN_ISSUES.md).

## 3. Giải đáp một số câu hỏi thường gặp (FAQ)

1. **Vì sao em chọn đặc trưng thủ công + ML cổ điển thay vì CNN end-to-end?**
   Mục tiêu của em là phân tích minh bạch từng bước (kiểm toán rò rỉ, cổng chất lượng có điều kiện, tách đóng góp từng khối đặc trưng) và giữ kích thước file model Stage 1 cực nhỏ (`480.2 KB`). Lưu ý: lợi thế độ trễ so với `MobileNetV3-Small` đúng trong bộ `v5_locked` (`21.58 ms` vs `48.70 ms`) nhưng đảo chiều trong bản lưu trữ `v8_rerun` (`27.66 ms` vs `16.69 ms`).
2. **Vì sao độ chính xác nội miền đạt `98.47%` mà sang `MLDID` chỉ còn `42.63%`?**
   `MangoLeafBD` chụp trong studio có nền đồng nhất và độ phân giải gắn với từng lớp bệnh (`Table 2`, mục 8 README). Khi đưa sang ảnh ngoài vườn `MLDID` (5 lớp chung, ánh sáng và nền tự nhiên khác biệt hoàn toàn), độ chính xác giảm mạnh; Canonical Pose giúp em phục hồi `+11.36%` (`31.27% → 42.63%`, `Table 7`), cho thấy tổng quát hóa ngoài miền vẫn là giới hạn mở.
3. **Nếu đưa ảnh không phải lá xoài vào cổng tin cậy thì hệ thống xử lý thế nào?**
   Hệ thống vẫn phân vào 1 trong 8 lớp đã học (cổng tin cậy chỉ quyết định dùng Stage 1 hay Stage 2, không có cơ chế từ chối ảnh ngoài tập đóng / open-set).

## 4. Giới hạn và sai khác đã ghi nhận

- Danh sách đầy đủ các điểm đối chiếu giữa notebook, văn bản, `manifest_MANGO_audited.csv` (`717/1,334/1,949`), các mục đã sửa trên `Fig02`/`Fig08`/`Fig10`, và so sánh `v5_locked` vs `v8_rerun` được em tổng hợp tại [`../../KNOWN_ISSUES.md`](../../KNOWN_ISSUES.md).
