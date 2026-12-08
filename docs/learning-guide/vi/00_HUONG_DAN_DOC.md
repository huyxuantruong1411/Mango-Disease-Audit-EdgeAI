# 00. Hướng dẫn đọc bộ tài liệu học tập

Bộ tài liệu này giúp người mới làm quen với Computer Vision (thị giác máy tính) và Machine Learning (học máy) hiểu trọn vẹn dự án **Mango-Disease-Audit-EdgeAI** từ nguyên lý cơ bản đến chi tiết triển khai và cách trả lời phản biện.

## Lộ trình học khuyến nghị

1. **Chương 01 ([`01_BAI_TOAN_VA_KIEN_TRUC.md`](01_BAI_TOAN_VA_KIEN_TRUC.md)):** Nắm bức tranh tổng thể: hệ thống nhận vào ảnh gì, trả ra gì, và 7 thuật ngữ bắt buộc dùng đúng khi thuyết minh.
2. **Chương 02 ([`02_DU_LIEU_AUDIT_VA_CHIA_TAP.md`](02_DU_LIEU_AUDIT_VA_CHIA_TAP.md)):** Hiểu vì sao dữ liệu studio có thể tạo độ chính xác ảo (rò rỉ mẫu vật và đường tắt nền) và cách pHash + histogram HSV gom nhóm mẫu vật.
3. **Chương 03 ([`03_XU_LY_ANH_VA_QUALITY_GATE.md`](03_XU_LY_ANH_VA_QUALITY_GATE.md)):** Hiểu cách tách vùng lá khỏi nền bằng thuật toán heuristic và 3 cổng chất lượng có điều kiện (nhiễu, lóa, tương phản).
4. **Chương 04 ([`04_TRICH_XUAT_DAC_TRUNG.md`](04_TRICH_XUAT_DAC_TRUNG.md)):** Biết cách một ảnh `128×128` biến thành vector `2,003` chiều qua 7 nhánh đặc trưng thủ công.
5. **Chương 05 ([`05_GIAM_CHIEU_VA_PHAN_LOAI.md`](05_GIAM_CHIEU_VA_PHAN_LOAI.md)):** Hiểu Block-PCA (`2,003 → 303` chiều), Temperature Scaling (hiệu chỉnh xác suất) và cổng tin cậy 2 giai đoạn.
6. **Chương 06 ([`06_THUC_NGHIEM_METRICS_VA_DOMAIN_SHIFT.md`](06_THUC_NGHIEM_METRICS_VA_DOMAIN_SHIFT.md)):** Đọc đúng ý nghĩa các bảng kết quả (`Table 1`–`Table 7`), Canonical Leaf Pose, CORAL và đánh đổi Edge CPU.
7. **Chương 07 ([`07_BAN_DO_CODE_CAU_HOI_VA_GIOI_HAN.md`](07_BAN_DO_CODE_CAU_HOI_VA_GIOI_HAN.md)):** Tra nhanh hàm nào nằm ở file nào, bộ câu hỏi vấn đáp thường gặp và các giới hạn cần thừa nhận thẳng thắn.
8. **Tài liệu tra cứu ([`08_THUAT_NGU_VA_CONG_THUC.md`](08_THUAT_NGU_VA_CONG_THUC.md)):** Bảng thuật ngữ, ký hiệu và công thức rút gọn.

## Quy tắc nguồn chuẩn (Source-of-truth)

- **Notebook gốc:** Theo [`notebooks/README.md`](../../../notebooks/README.md), file [`notebooks/Agri_EdgeAI_Mango_Research_fixed_v5.ipynb`](../../../notebooks/Agri_EdgeAI_Mango_Research_fixed_v5.ipynb) là tài liệu thực nghiệm chính thức (`SEED = 20261022`).
- **Package `src/mango_edge_cv/`:** Là mã nguồn mô-đun hóa hỗ trợ kiểm thử và chạy CLI. Khi chi tiết nhỏ giữa notebook và module khác nhau, cần đối chiếu cả hai (xem [`../../KNOWN_ISSUES.md`](../../KNOWN_ISSUES.md)).
- **Số liệu trong bộ hướng dẫn này:** Lấy từ bộ CSV `v5_locked` trong [`results/tables/`](../../../results/tables/). Các ảnh lá trong 20 hình minh họa (`F01`–`F20`) là **ảnh lá tổng hợp bằng code**; phần chú thích ở chân mỗi hình luôn ghi rõ nguồn gốc này.
