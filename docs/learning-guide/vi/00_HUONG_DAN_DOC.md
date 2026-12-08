# 00. Hướng dẫn đọc bộ tài liệu học tập

Trong bộ tài liệu này, em giải thích toàn bộ dự án **Mango-Disease-Audit-EdgeAI** theo cách dễ tiếp cận nhất cho bất kỳ ai muốn tìm hiểu từ nguyên lý Computer Vision (thị giác máy tính) và Machine Learning (học máy) cơ bản cho đến chi tiết cài đặt trong mã nguồn.

## Lộ trình đọc từng chương

1. **Chương 01 ([`01_BAI_TOAN_VA_KIEN_TRUC.md`](01_BAI_TOAN_VA_KIEN_TRUC.md)):** Em trình bày bức tranh tổng thể: hệ thống nhận vào ảnh gì, trả ra gì, và 7 quy ước thuật ngữ xuyên suốt dự án.
2. **Chương 02 ([`02_DU_LIEU_AUDIT_VA_CHIA_TAP.md`](02_DU_LIEU_AUDIT_VA_CHIA_TAP.md)):** Em giải thích vì sao dữ liệu chụp trong studio có thể tạo độ chính xác ảo (rò rỉ mẫu vật và đường tắt nền) và cách em dùng pHash + histogram HSV để gom nhóm mẫu vật.
3. **Chương 03 ([`03_XU_LY_ANH_VA_QUALITY_GATE.md`](03_XU_LY_ANH_VA_QUALITY_GATE.md)):** Em trình bày cách tách vùng lá khỏi nền bằng thuật toán heuristic và 3 cổng chất lượng có điều kiện (nhiễu, lóa, tương phản).
4. **Chương 04 ([`04_TRICH_XUAT_DAC_TRUNG.md`](04_TRICH_XUAT_DAC_TRUNG.md)):** Em giải thích từng bước cách một ảnh `128×128` biến thành vector `2,003` chiều qua 7 nhánh đặc trưng thủ công.
5. **Chương 05 ([`05_GIAM_CHIEU_VA_PHAN_LOAI.md`](05_GIAM_CHIEU_VA_PHAN_LOAI.md)):** Em đi vào cơ chế Block-PCA (`2,003 → 303` chiều), Temperature Scaling (hiệu chỉnh xác suất) và cổng tin cậy 2 giai đoạn.
6. **Chương 06 ([`06_THUC_NGHIEM_METRICS_VA_DOMAIN_SHIFT.md`](06_THUC_NGHIEM_METRICS_VA_DOMAIN_SHIFT.md)):** Em diễn giải ý nghĩa từng bảng kết quả (`Table 1`–`Table 7`), Canonical Leaf Pose, CORAL và đánh đổi hiệu năng trên Edge CPU.
7. **Chương 07 ([`07_BAN_DO_CODE_CAU_HOI_VA_GIOI_HAN.md`](07_BAN_DO_CODE_CAU_HOI_VA_GIOI_HAN.md)):** Em lập bản đồ tra nhanh hàm nào nằm ở file nào, giải đáp một số thắc mắc thường gặp và nêu rõ các giới hạn của hệ thống.
8. **Tài liệu tra cứu ([`08_THUAT_NGU_VA_CONG_THUC.md`](08_THUAT_NGU_VA_CONG_THUC.md)):** Bảng thuật ngữ, ký hiệu và công thức rút gọn để tra cứu nhanh.

## Quy tắc nguồn chuẩn (Source-of-truth)

- **Notebook gốc:** Theo [`notebooks/README.md`](../../../notebooks/README.md), file [`notebooks/Agri_EdgeAI_Mango_Research_fixed_v5.ipynb`](../../../notebooks/Agri_EdgeAI_Mango_Research_fixed_v5.ipynb) là tài liệu thực nghiệm chính thức (`SEED = 20261022`).
- **Package `src/mango_edge_cv/`:** Là mã nguồn mô-đun hóa hỗ trợ kiểm thử và chạy CLI. Khi chi tiết nhỏ giữa notebook và module có khác biệt, em ghi nhận đầy đủ trong [`../../KNOWN_ISSUES.md`](../../KNOWN_ISSUES.md).
- **Số liệu trong bộ hướng dẫn này:** Em lấy trực tiếp từ bộ CSV `v5_locked` trong [`results/tables/`](../../../results/tables/). Các ảnh lá vẽ trong 20 hình minh họa (`F01`–`F20`) là **ảnh lá tổng hợp bằng code**; phần chú thích ở chân mỗi hình luôn ghi rõ nguồn gốc này.
