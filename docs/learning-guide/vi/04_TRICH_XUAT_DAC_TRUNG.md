# 04. Trích xuất Đặc trưng Thủ công (`2,003` chiều)

## 1. Tổng quan 7 nhánh đặc trưng dùng chung Sobel

Sau tiền xử lý, ảnh `256×256` được thu về lưới thống nhất `128×128` trong `extract_fast_all_branches` ([`features.py`](../../../src/mango_edge_cv/features.py)). Thay vì tính lại đạo hàm ảnh ở nhiều hàm khác nhau, em cho chạy **duy nhất một lần bộ lọc Sobel `3×3`** để thu được `G_x`, `G_y`, biên độ gradient `M` và góc hướng `Θ`, rồi dùng chung cho nhiều nhánh.

Tổng số chiều thô là `2,003` chiều, em chia làm hai khối rõ rệt:
- **Khối màu – kết cấu – chất lượng (`239` chiều):** HSV (`52`) + CIE-LAB (`57`) + LBP (`28`) + 5-Patch (`45`) + vector chất lượng `q` (`7`) + MGCT (`50`).
- **Khối hình dạng biên HOG (`1,764` chiều):** chiếm `88.1%` tổng số chiều ban đầu (`1,764 / 2,003`).

<!-- BEGIN illustration F08 -->
![Bảng bảy nhánh với hình minh họa nhỏ và thanh tỷ lệ cho 2,003 chiều.](../assets/vi/F08_seven_branches_ledger.png)

*Hình 8. Sổ cái chiều: 52+57+28+45+7+50 = 239; cộng HOG 1,764 = 2,003.*
<!-- replaces ../assets/vi/04_feature_dimensions.svg (keep or remove the old reference) -->
<!-- END illustration F08 -->

## 2. Nhánh 3 — LBP (`28` chiều): đọc kết cấu bề mặt

Local Binary Pattern (LBP) mô tả độ nhám, đốm nấm hay mảng phấn trắng bằng cách so sánh mỗi pixel trung tâm với 8 pixel hàng xóm xung quanh để tạo mã nhị phân 8 bit (`0..255`).

Để giảm kích thước và giữ tính bất biến xoay, em dùng bảng tra cứu tĩnh `_LBP_RIU2_LUT` (256 phần tử) trong `features.py` để gộp các mẫu xoay đều (`rotation-invariant uniform`, `riu2`) có tối đa 2 lần chuyển bit `0↔1` vào các nhóm `0..8` và gom mọi mẫu phức tạp còn lại vào nhóm `9` (tổng `10` bin). Tính ở hai bán kính `R = 1` (`10` chiều) và `R = 2` (`10` chiều), cộng thêm `8` giá trị entropy cục bộ theo vùng → `10 + 10 + 8 = 28` chiều.

<!-- BEGIN illustration F09 -->
![Ví dụ tính LBP trên vùng 3×3, bản đồ LBP thật và cấu thành 28 chiều.](../assets/vi/F09_lbp_texture_walkthrough.png)

*Hình 9. Vùng 3×3 → mã 8 bit → rút gọn riu2 còn 10 nhóm → histogram 28 chiều (10+10+8).*
<!-- END illustration F09 -->

## 3. Nhánh 4 — Shared-Sobel HOG (`1,764` chiều): mô tả hướng đường biên

Trong `compute_hog_128` ([`features.py`](../../../src/mango_edge_cv/features.py)), từ bản đồ biên độ và góc hướng Sobel trên ảnh `128×128`, em thực hiện:

1. Chia ảnh thành lưới `8×8` ô (`cell`), mỗi ô kích thước `16×16` pixel.
2. Trong mỗi ô, mỗi pixel bỏ phiếu trọng số biên độ vào `9` bin hướng trong `[0°, 180°)` bằng nội suy tuyến tính giữa hai bin kề nhau.
3. Gom nhóm `2×2` ô thành một khối (`block`) trượt chồng lấn 50%: có `7×7 = 49` khối, mỗi khối chứa `2 × 2 × 9 = 36` giá trị.
4. Chuẩn hóa L2-Hys trên từng khối (chuẩn hóa L2, cắt ngưỡng `0.2`, rồi chuẩn hóa L2 lại) để giảm nhạy cảm với thay đổi ánh sáng tổng thể.
5. Ghép `49 × 36 = 1,764` chiều. *(Số liệu chuẩn trong `features.py` là `8×8` ô kích thước `16×16` px và `9` bin hướng; `README.md` mục 4.1 đã được đồng bộ theo đúng cài đặt này.)*

<!-- BEGIN illustration F10 -->
![Các bước HOG với ví dụ Sobel 3×3, que hướng thật trên mỗi ô và ví dụ chuẩn hóa L2-Hys.](../assets/vi/F10_hog_edges_walkthrough.png)

*Hình 10. Sobel → bỏ phiếu 9 hướng → ô 16×16 → khối 2×2 (49 khối × 36 = 1,764) → L2-Hys.*
<!-- END illustration F10 -->

## 4. Các nhánh không gian, màu-cạnh và chất lượng (`HSV`, `LAB`, `5-Patch`, `MGCT`, `q`)

- **HSV (`52` chiều):** Histogram `16` bin cho mỗi kênh `H, S, V` (`48`) + trung bình `H, S` (`2`) + độ lệch chuẩn `S, V` (`2`) = `52` chiều.
- **CIE-LAB (`57` chiều):** Histogram `16` bin cho mỗi kênh `L*, a*, b*` (`48`) + trung bình, độ lệch chuẩn và độ lệch (skewness) của cả 3 kênh (`9`) = `57` chiều.
- **5-Patch (`45` chiều):** Lấy 5 vùng trên ảnh `128×128` (4 góc + tâm) và tính thống kê `RGB` (`5 × 9 = 45` chiều) để giữ thông tin phân bố không gian.
- **MGCT (`50` chiều):** Multi-Grid Chromatic-Texture trên 5 vùng (`5 × 10 = 50` chiều), kết hợp thống kê màu, entropy cục bộ và biến thiên gradient.
- **Vector chất lượng `q` (`7` chiều):** Chứa 7 đại lượng vật lý của ảnh (`σ̂_MAD`, `r_glare`, `mean(L*)`, `std(L*)`, `P95−P5(L*)`, `Var(Laplacian)`, entropy Shannon).

<!-- BEGIN illustration F11 -->
![Vị trí các vùng 5-Patch và MGCT trên ảnh 128×128, bảng bảy giá trị chất lượng.](../assets/vi/F11_spatial_quality_features.png)

*Hình 11. 5-Patch (5×9 = 45 D), MGCT (5×10 = 50 D), vector chất lượng q (7 D) và cách đếm chiều của HSV/LAB.*
<!-- END illustration F11 -->
