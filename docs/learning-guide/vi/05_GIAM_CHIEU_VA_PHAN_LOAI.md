# 05. Giảm chiều Block-PCA và Phân loại Hai giai đoạn

## 1. Block-PCA cân bằng năng lượng (`2,003 → 303` chiều)

Nếu em đưa thẳng vector `2,003` chiều vào bộ phân loại tuyến tính, `1,764` chiều HOG (mang nhiều nhiễu biên tần số cao) sẽ lấn át `239` chiều màu-kết cấu với tỷ lệ `7.38 : 1`. Bằng chứng từ `Table 3`: `M2` (HSV+LBP, `80` D) đạt `97.35%`, nhưng khi ghép thêm HOG (`M4`, `1,844` D), accuracy tụt xuống `86.61%`, và ngay cả khi cộng thêm các nhánh khác (`M9`, `2,003` D) cũng chỉ lên `92.05%`.

Lớp `BlockPCACompressor` trong [`models.py`](../../../src/mango_edge_cv/models.py) giải quyết hiện tượng loãng chiều này qua 3 bước (đều chỉ fit trên `Train_Orig`):

1. **Tách hai khối:** Chuẩn hóa Z-score riêng cho `x_ct` (`239` D) và `x_hog` (`1,764` D).
2. **Nén riêng HOG:** Chiếu `x_hog` lên `k = 64` thành phần chính đầu tiên (`PCA(n_components=64)`), giữ nguyên `239` chiều màu-kết cấu-chất lượng.
3. **Cân bằng năng lượng RMS (`γ = 0.45`):** Nhân khối HOG đã nén với hệ số `α_hog = 0.45 · RMS(X_ct) / RMS(Z_hog)` rồi ghép lại thành vector `239 + 64 = 303` chiều.

Nhờ vậy, `M10` nhảy vọt từ `92.05%` (`M9`) lên `97.91%` (`Table 3`, `p < 0.0001` theo kiểm định McNemar). Tuy nhiên, em cũng chỉ rõ rằng khoảng tin cậy bootstrap 95% của `M2` (`[0.9607, 0.9848]`), `M10` (`[0.9656, 0.9891]`) và hệ thống có cổng tin cậy (`[0.9712, 0.9932]`) giao nhau khá mạnh.

<!-- BEGIN illustration F12 -->
![Thanh năng lượng, sơ đồ Block-PCA, trực giác PCA và biểu đồ ablation.](../assets/vi/F12_block_pca_balance.png)

*Hình 12. HOG chiếm 88% số chiều; nén riêng 1,764 → 64, cân năng lượng bằng hệ số 0.45; bằng chứng ablation M2/M4/M9/M10.*
<!-- END illustration F12 -->

## 2. Temperature Scaling và ECE (Hiệu chỉnh xác suất)

Một mô hình có accuracy cao vẫn có thể dự đoán "quá tự tin" hoặc "quá rụt rè". Nếu Stage 1 báo tự tin `90%` nhưng thực tế chỉ đúng `75%`, cổng tin cậy ở bước sau sẽ cho qua những ca có nguy cơ sai.

Trong `CalibratedConfidenceGatedSystem` ([`models.py`](../../../src/mango_edge_cv/models.py)), em giữ nguyên thứ tự các lớp (nên không đổi nhãn dự đoán của Stage 1) bằng cách chia logit cho một nhiệt độ vô hướng `T`: `P_1 = softmax(s_1 / T)`. Giá trị `T*` được chọn bằng cách cực tiểu hóa Negative Log-Likelihood (NLL) trên tập `Val_Orig` trong lưới `61` điểm `[0.25, 4.0]` (đạt `T* = 0.758`, giúp `ECE` đạt `0.0094` ở `Table 4`). **ECE (Expected Calibration Error)** đo độ lệch trung bình có trọng số giữa độ tự tin trung bình và độ chính xác thực tế qua `15` bin.

<!-- BEGIN illustration F13 -->
![Ví dụ softmax theo nhiệt độ, đường NLL, bảng ECE giả lập và ECE thật.](../assets/vi/F13_temperature_scaling_ece.png)

*Hình 13. Nhiệt độ T làm xác suất sắc/mềm hơn (không đổi nhãn); T* chọn bằng cực tiểu NLL trên Validation; ECE đo độ khớp giữa confidence và độ đúng.*
<!-- END illustration F13 -->

## 3. Cổng tin cậy hai giai đoạn (`τ = 0.65`)

Sau khi có phân phối `P_1` đã hiệu chỉnh từ Stage 1 (Logistic Regression chuẩn hóa L2, chọn `C` trên `Val_Orig`):

- **Đường nhanh (`max(P_1) ≥ 0.65`):** Chấp nhận ngay dự đoán của Stage 1 (`98.47%` số mẫu test trên `MangoLeafBD`, chỉ tốn `0.48 ms` cho bộ phân loại trong `Table 6`).
- **Đường chậm (`max(P_1) < 0.65`):** Chỉ `1.53%` ca khó trên `Table 4` mới kích hoạt tổ hợp Stage 2 gồm 3 mô hình phi tuyến: `0.55 · P_SVM + 0.30 · P_MLP + 0.15 · P_kNN` (trong [`models.py`](../../../src/mango_edge_cv/models.py): RBF-SVM `C=3.0`, MLP `(128,)` `α=0.5`, Cosine-kNN `k=7`). Xác suất cuối cùng trộn `0.30 · P_1 + 0.70 · P_2`, nâng accuracy test nội miền lên `98.47%` (Macro-F1 `0.9836`, `AURC = 0.00158`).

**Lưu ý quan trọng về thuật ngữ:** Em dùng cổng tin cậy như một cơ chế phân bổ tài nguyên có chọn lọc nhằm cân bằng tốc độ và độ chính xác; đây **không phải** bảo chứng dự đoán chắc chắn đúng ("not a guarantee"), và **không phải** nhận dạng tập mở (open-set detection) để từ chối ảnh không phải lá xoài hay bệnh lạ ngoài 8 lớp đã học.

<!-- BEGIN illustration F14 -->
![Ba ví dụ ảnh, bảng tính Stage 2 và đồ thị đánh đổi ngưỡng.](../assets/vi/F14_confidence_gate_walkthrough.png)

*Hình 14. τ = 0.65: ảnh tự tin đi đường nhanh; ảnh lưỡng lự sang Stage 2 (0.30·P₁ + 0.70·P₂); đánh đổi τ từ Table 4.*
<!-- replaces ../assets/vi/05_two_stage_gate.svg (keep or remove the old reference) -->
<!-- END illustration F14 -->
