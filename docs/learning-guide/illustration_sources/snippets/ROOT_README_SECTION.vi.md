<!-- BEGIN visual-guide-vi -->
## Hướng dẫn trực quan

Các hình dưới đây giải thích pipeline từ đầu cho người mới. Toàn bộ 20 hình và giải thích chi tiết nằm trong [learning-guide](docs/learning-guide/README.md).

![Sơ đồ bảy bước từ ảnh lá xoài đến nhãn bệnh, kèm kích thước dữ liệu ở từng bước.](docs/learning-guide/assets/vi/F01_pipeline_one_image.png)

*Hình 1. Một ảnh đi qua hệ thống: chuẩn hóa → tách lá + 3 cổng chất lượng → 7 nhánh đặc trưng (2,003 D) → Block-PCA (303 D) → Stage 1 → cổng tin cậy → Stage 2 (nếu cần).*

![So sánh random split và group split, kích thước năm fold, và bảng thành phần nào fit trên tập nào.](docs/learning-guide/assets/vi/F05_split_protocol_group_kfold.png)

*Hình 5. Random split gây rò rỉ (39.0%); StratifiedGroupKFold giữ mỗi nhóm trong một tập (0.0%); và bảng 'ai học từ tập nào'.*

![Thanh năng lượng, sơ đồ Block-PCA, trực giác PCA và biểu đồ ablation.](docs/learning-guide/assets/vi/F12_block_pca_balance.png)

*Hình 12. HOG chiếm 88% số chiều; nén riêng 1,764 → 64, cân năng lượng bằng hệ số 0.45; bằng chứng ablation M2/M4/M9/M10.*

![Ba ví dụ ảnh, bảng tính Stage 2 và đồ thị đánh đổi ngưỡng.](docs/learning-guide/assets/vi/F14_confidence_gate_walkthrough.png)

*Hình 14. τ = 0.65: ảnh tự tin đi đường nhanh; ảnh lưỡng lự sang Stage 2 (0.30·P₁ + 0.70·P₂); đánh đổi τ từ Table 4.*

![Biểu đồ Table 7 có mức ngẫu nhiên, bảng gọi tên giao thức và trực giác CORAL.](docs/learning-guide/assets/vi/F17_domain_shift_coral.png)

*Hình 17. Nội miền ≈ 99% nhưng MLDID chỉ ≈ 31–43% (ngẫu nhiên = 20%); CORAL là thích nghi không giám sát transductive, không phải zero-shot.*

<!-- END visual-guide-vi -->