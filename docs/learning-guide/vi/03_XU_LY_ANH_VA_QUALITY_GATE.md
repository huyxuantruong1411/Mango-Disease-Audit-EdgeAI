# 03. Tiền xử lý Ảnh và Ba Cổng Chất lượng (Quality Gates)

## 1. Chuẩn hóa đầu vào và tách vùng lá bằng thuật toán heuristic

Trước khi đo chất lượng hay trích xuất đặc trưng, mỗi ảnh RGB được em cắt trung tâm (`r = 0.88`) và đưa về kích thước `256×256` (`read_and_standardize_rgb` trong [`preprocessing.py`](../../../src/mango_edge_cv/preprocessing.py)).

Hàm `segment_plant_organ_roi` tách lá khỏi nền bằng **luật heuristic theo màu sắc và hình thái học** (không phải mạng neural phân đoạn):

1. Tính độ nổi bật sắc độ CIE-LAB `C* = sqrt((a* − 128)² + (b* − 128)²)`.
2. Tính bản đồ điểm nổi bật lai `S_roi = clip(0.60·S + 1.25·C*, 0, 255)`: cách kết hợp này giúp em giữ được cả mô xanh (độ bão hòa `S` cao) lẫn vết bệnh hoại tử nâu/vàng (`C*` cao).
3. Áp dụng ngưỡng Otsu tự động trên `S_roi`, sau đó xóa nền studio (`(V > 230 & S < 28)` hoặc `V < 15`) và lề biên `3%`.
4. Lọc hình thái học với nhân elip `7×7`: đóng (`closing`, 2 vòng) để lấp lỗ hổng trên lá, rồi mở (`opening`, 1 vòng) để bỏ nhiễu rời.
5. Chọn thành phần liên thông 8 hướng lớn nhất nếu diện tích nằm trong `[4%, 92%]` khung ảnh (nếu không thỏa, dùng elip dự phòng ở giữa ảnh).

<!-- BEGIN illustration F06 -->
![Các bản đồ trung gian của thuật toán tách lá và minh họa phép hình thái trên lưới 9×9.](../assets/vi/F06_roi_segmentation_steps.png)

*Hình 6. Điểm nổi bật 0.60·S + 1.25·Chroma → ngưỡng Otsu → loại nền studio → closing/opening → thành phần liên thông lớn nhất.*
<!-- END illustration F06 -->

## 2. Ba cổng chất lượng có điều kiện (`apply_adaptive_quality_preprocessing`)

Áp dụng tăng tương phản hoặc làm trơn vô điều kiện lên mọi ảnh sẽ làm mờ gân lá sạch và khuếch đại nhiễu cảm biến (trên `Table 5`, CLAHE vô điều kiện ở mức nhiễu `σ = 10` tụt Macro-F1 xuống `0.4207`, thấp hơn cả ảnh thô `0.5114`). Vì vậy, em thiết kế cơ chế chỉ đo và sửa lỗi **bên trong vùng mặt nạ lá** qua ba cổng tuần tự:

1. **Cổng 1 — Ước lượng nhiễu bằng MAD (Donoho–Johnstone):**
   - Lấy phần dư tần số cao `R = I_gray − MedianBlur_3×3(I_gray)` bên trong tiền cảnh, rồi tính `σ̂_MAD = median(|R − median(R)|) / 0.6745`.
   - Nếu `σ̂_MAD ≥ 10.0`: chạy `MedianBlur 3×3` rồi `GaussianBlur (σ = 0.65)`.
   - Nếu `5.5 ≤ σ̂_MAD < 10.0`: chạy `GaussianBlur 3×3 (σ = 0.55)`.
   - Nếu `σ̂_MAD < 5.5`: bỏ qua làm trơn hoàn toàn.
   - *(Lưu ý: `σ̂_MAD` đo trên phần dư `3×3` xấp xỉ `0.59 × σ` của nhiễu trắng tiêm vào, nên không đồng nhất trực tiếp giá trị `σ̂` với nhãn `σ` ở `Table 5`.)*
2. **Cổng 2 — Giảm lóa đèn flash ở vùng trung tâm (`72%` giữa ảnh):**
   - Tìm pixel có `V > 238 & S < 38` bên trong `valid_mask`. Nếu tỷ lệ lóa `r_glare` nằm trong `[0.003, 0.22]`, giãn nở mặt nạ lóa (`5×5` elip) và thay thế bằng nội suy lân cận `GaussianBlur 11×11 (σ = 2.5)`.
   - *(Lưu ý kỹ thuật từ [`PROVENANCE_AND_DISCREPANCIES.md`](../illustration_sources/docs/PROVENANCE_AND_DISCREPANCIES.md): hàm `_usable_foreground_mask` loại pixel `V > 222 & S < 30`, nên thực tế cổng lóa chỉ đếm vùng `30 ≤ S < 38`; cần kiểm chứng tỷ lệ kích hoạt trên ảnh thật trước khi khẳng định mức độ khử lóa.)*
3. **Cổng 3 — Cân bằng tương phản kênh `L*` trên tiền cảnh:**
   - Trên các pixel lá không bị lóa, nếu độ lệch chuẩn `std(L*) < 38.0` hoặc khoảng phân vị `P95 − P5 < 132.0`, hệ thống kéo giãn tuyến tính `[P2, P98] → [12, 242]` và chạy CLAHE nhẹ (`clipLimit = 1.55`, lưới `8×8`) chỉ cho vùng lá.

Theo `Table 5`, quy trình có cổng chất lượng của em đạt `0.8647` Macro-F1 ở `σ = 10` (`+0.3533` so với ảnh thô `0.5114`) và `0.8012` ở điều kiện thiếu sáng `-40%`.

<!-- BEGIN illustration F07 -->
![Ba cổng chất lượng với ví dụ số, kết quả thật của code và biểu đồ Table 5.](../assets/vi/F07_quality_gates_three.png)

*Hình 7. Nhiễu (MAD, ngưỡng 5.5/10), lóa (V>238 & S<38, 0.3–22%), tương phản (std L*<38 hoặc P95−P5<132) — kiểm tra trước, xử lý sau.*
<!-- replaces ../assets/vi/03_quality_gates.svg (keep or remove the old reference) -->
<!-- END illustration F07 -->
