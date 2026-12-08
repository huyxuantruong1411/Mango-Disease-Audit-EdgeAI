# 01. Bài toán và Kiến trúc Hệ thống

## 1. Hệ thống của em giải quyết bài toán gì?

Trong dự án này, em giải quyết bài toán **phân loại ảnh (image classification)** bệnh trên lá xoài trong điều kiện tài nguyên tính toán hạn chế (Edge CPU đơn nhân). Đầu vào là một bức ảnh lá xoài (8 lớp bệnh trong `MangoLeafBD` hoặc 5 lớp chung khi kiểm thử ngoài miền trên `MLDID`), và đầu ra là một nhãn bệnh dự đoán kèm xác suất đã hiệu chỉnh.

Nghiên cứu của em tập trung trả lời bốn vấn đề cốt lõi:

1. **Độ tin cậy của tập dữ liệu:** Ảnh chụp lặp lại cùng một chiếc lá (xoay, phóng to, chụp liên tiếp) có bị lọt sang cả tập train và test không? Nền giấy studio có trở thành "đường tắt" giúp mô hình đoán đúng mà không cần nhìn lá không?
2. **Độ bền quang học trên thiết bị biên:** Làm sao xử lý nhiễu cảm biến, đốm lóa đèn flash hoặc vùng lá tối mà không làm mờ ảnh sạch?
3. **Gọn nhẹ nhưng vẫn chính xác:** Làm sao chạy trên CPU đơn nhân mà không cần mạng CNN nặng hàng chục MB?
4. **Chuyển sang ảnh ngoài vườn:** Mô hình học trên ảnh studio đạt kết quả cao thì khi đưa sang ảnh chụp thực địa (`MLDID`) hiệu năng thay đổi thế nào?

## 2. Luồng xử lý một bức ảnh qua hệ thống

Ở cấp độ vận hành (inference), một bức ảnh RGB đi qua năm bước chính mà em thiết kế như sau:

1. **Chuẩn hóa kích thước:** Cắt vùng trung tâm (`r = 0.88`) và đưa về ảnh `256×256×3`.
2. **Tách vùng lá (ROI) + 3 cổng chất lượng:** Tạo mặt nạ lá nhị phân bằng heuristic HSV + CIE-LAB, rồi kiểm tra có điều kiện 3 cổng (nhiễu MAD, lóa flash, tương phản `L*`).
3. **Trích xuất 7 nhánh đặc trưng (`128×128` → `2,003` chiều):** Dùng chung một lần tính đạo hàm Sobel `3×3` để trích xuất HSV (`52`), CIE-LAB (`57`), LBP (`28`), 5-Patch (`45`), vector chất lượng `q` (`7`), MGCT (`50`) và HOG (`1,764`).
4. **Nén bằng Block-PCA (`2,003 → 303` chiều):** Giữ nguyên `239` chiều màu-kết cấu-chất lượng, nén riêng `1,764` chiều HOG xuống `64` trục chính và cân bằng năng lượng RMS với hệ số `γ = 0.45`.
5. **Phân loại hai giai đoạn có cổng tin cậy:**
   - **Stage 1 (đường nhanh):** Logistic Regression chuẩn hóa L2 kèm Temperature Scaling (`T* = 0.758`). Nếu xác suất lớn nhất `p_max ≥ τ = 0.65`, hệ thống trả kết quả ngay (`98.47%` số mẫu test trên `MangoLeafBD`, Table 4).
   - **Stage 2 (đường chậm):** Chỉ các ảnh lưỡng lự (`p_max < 0.65`, chiếm `1.53%`) mới được chuyển sang tổ hợp phi tuyến (RBF-SVM, MLP-128, Cosine-kNN) và trộn xác suất theo tỷ lệ `0.30 · P1 + 0.70 · P2`.

<!-- BEGIN illustration F01 -->
![Sơ đồ bảy bước từ ảnh lá xoài đến nhãn bệnh, kèm kích thước dữ liệu ở từng bước.](../assets/vi/F01_pipeline_one_image.png)

*Hình 1. Một ảnh đi qua hệ thống: chuẩn hóa → tách lá + 3 cổng chất lượng → 7 nhánh đặc trưng (2,003 D) → Block-PCA (303 D) → Stage 1 → cổng tin cậy → Stage 2 (nếu cần).*
<!-- replaces ../assets/vi/01_architecture.svg (keep or remove the old reference) -->
<!-- END illustration F01 -->

## 3. Dự án này LÀ gì — và KHÔNG PHẢI là gì

Để tránh hiểu nhầm phạm vi kỹ thuật của hệ thống, em quy ước rõ các ranh giới sau:

- Đây là **phân loại ảnh (image classification)** — **không phải** phát hiện đối tượng (object detection) hay khoanh vùng bệnh theo từng đốm bệnh.
- Khâu tách lá là **tách tiền cảnh theo luật heuristic (heuristic foreground segmentation)** — **không phải** mạng neural phân đoạn được huấn luyện như U-Net.
- Bộ trích xuất đặc trưng và phân loại là **đặc trưng thủ công + Machine Learning cổ điển** — **không phải** CNN end-to-end.
- Kết quả `98.47%` (Table 4) là kết quả **nội miền (in-domain)** trên `MangoLeafBD`, hoàn toàn khác với **đánh giá zero-shot ngoài miền** trên `MLDID` (`42.63%`, Table 7) hay **thích nghi không giám sát transductive CORAL** (`31.43%`, Table 7).
- Cổng tin cậy (`τ = 0.65`) là cơ chế giảm chi phí tính toán — **không phải** bảo chứng dự đoán luôn đúng, và **không phải** nhận dạng tập mở (open-set recognition) cho bệnh lạ.
- Kích thước `480.2 KB` là dung lượng file mô hình Stage 1 trên đĩa, khác với bộ nhớ tiến trình (~`1,859 MB` RSS trong `Table 6` bộ `v5_locked`).

<!-- BEGIN illustration F02 -->
![Bảng hai cột đối chiếu những điều dự án là và không phải.](../assets/vi/F02_scope_is_and_is_not.png)

*Hình 2. Bảy cặp phát biểu 'là / không phải' giúp dùng từ chính xác khi mô tả dự án.*
<!-- END illustration F02 -->
