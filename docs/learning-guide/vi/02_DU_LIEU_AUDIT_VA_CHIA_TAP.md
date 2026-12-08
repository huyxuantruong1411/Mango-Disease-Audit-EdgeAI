# 02. Dữ liệu, Kiểm toán Mẫu vật và Chia tập

## 1. Hai bộ dữ liệu em sử dụng trong nghiên cứu

- **MangoLeafBD (Bangladesh — CC BY-NC 3.0):** `4,000` ảnh thuộc `8` lớp (`500` ảnh/lớp): `Anthracnose`, `Bacterial_Canker`, `Cutting_Weevil`, `Die_Back`, `Gall_Midge`, `Healthy`, `Powdery_Mildew`, `Sooty_Mold` (DOI dataset [`10.17632/hxsnvwty3r.1`](https://doi.org/10.17632/hxsnvwty3r.1); bài báo mô tả Ahmed et al., 2023, DOI [`10.1016/j.dib.2023.108941`](https://doi.org/10.1016/j.dib.2023.108941)). Tài liệu gốc mô tả khoảng `1,800` lá riêng biệt và các ảnh còn lại tạo bằng zoom/xoay. Đây là tập chính em dùng để huấn luyện và đánh giá nội miền.
- **MLDID (Bangladesh — CC BY 4.0):** `3,000` ảnh thực địa kích thước chuẩn `512×512` (DOI [`10.17632/jpwtpv2c4s.1`](https://doi.org/10.17632/jpwtpv2c4s.1), Rahman et al., 2024) thuộc `5` lớp giao với `MangoLeafBD`, được em dùng để kiểm thử ngoài miền (cross-dataset). Lưu ý trên trang Mendeley gốc, các lớp được ghi nguyên văn là *"Healthy Leaves"*, *"Gall Mid Disease"*, *"Die Back Disease"*, *"Bacterial Cancer Disease"* và *"Anthracnose Disease"*, được code của em ánh xạ sang `Healthy`, `Gall_Midge`, `Die_Back`, `Bacterial_Canker`, `Anthracnose`. *(Giấy phép MIT của repo chỉ áp dụng cho mã nguồn; hai bộ ảnh giữ giấy phép riêng.)*

## 2. Vì sao chia ngẫu nhiên gây rò rỉ dữ liệu (Data Leakage)?

Trong các bộ ảnh studio, cùng một chiếc lá vật lý thường được chụp nhiều lần (xoay 90°/180°/270°, phóng to, hoặc chụp liên tiếp). Nếu em chia tập train/val/test ngẫu nhiên theo từng ảnh, các biến thể của cùng một chiếc lá sẽ xuất hiện ở cả tập train lẫn test, khiến độ chính xác bị thổi phồng do mô hình "nhớ mặt lá" thay vì học đặc điểm bệnh.

Ngoài ra, phép kiểm toán 5 góc nhìn (`Table 2`) mà em thực hiện còn cho thấy nền studio cũng mang tín hiệu giả: chỉ dùng **phần nền (đã che sạch lá)** vẫn đạt `94.84%`, 4 góc `32×32` đạt `85.08%`, và chỉ 7 đặc trưng metadata của file đạt `59.14%` (so với mức đoán ngẫu nhiên 8 lớp là `12.50%`).

## 3. Nhận diện "cùng một chiếc lá" bằng pHash + Histogram HSV

Trong `src/mango_edge_cv/audit.py` (`compute_phash_and_hsv_signature`), em so sánh hai ảnh cùng lớp qua hai tiêu chí bổ sung cho nhau:

1. **pHash 64 bit (dựa trên 2D-DCT):** Ảnh được chuyển sang mức xám, thu về `32×32` và biến đổi DCT 2 chiều, lấy khối tần số thấp `8×8`. Trong code thực tế (`audit.py` dòng 36), ngưỡng trung vị được tính trên `49` hệ số `dct_mat[1:, 1:]` (bỏ hàng 0 và cột 0), sau đó so sánh toàn bộ `64` hệ số với trung vị đó để tạo chuỗi `64` bit. Hai ảnh gần nhau về cấu trúc nếu khoảng cách Hamming `≤ 6`. *(Lưu ý: `Fig02` đã được em cập nhật đồng bộ từ "63 AC coefficients" sang `49` hệ số `dct[1:, 1:]` — xem [`../../KNOWN_ISSUES.md`](../../KNOWN_ISSUES.md)).*
2. **Histogram màu HSV vùng trung tâm (`60%` giữa ảnh):** Do phép xoay 90°/180° làm đổi vị trí tần số DCT nhưng không đổi phân bố màu vùng giữa lá, em lấy `60%` trung tâm (`0.20..0.80`), resize `64×64`, tính histogram 2D Hue×Saturation (`12×8 = 96` chiều, chuẩn hóa L2) và đo độ tương đồng cosine. Ngưỡng liên kết là `cosine ≥ 0.992`.
3. **Luật nối OR:** Hai ảnh `i, j` trong cùng lớp được nối cạnh nếu `Hamming ≤ 6` **HOẶC** `HSV cosine ≥ 0.992`.

<!-- BEGIN illustration F03 -->
![Các bước tạo pHash và histogram HSV, kèm bảng so sánh năm biến thể của một chiếc lá.](../assets/vi/F03_phash_hsv_same_leaf.png)

*Hình 3. pHash 64 bit (khoảng cách Hamming ≤ 6) và histogram màu HSV (cosine ≥ 0.992); luật OR nối hai ảnh nếu một trong hai đạt ngưỡng.*
<!-- END illustration F03 -->

## 4. Từ cặp ảnh tới nhóm mẫu vật (Connected Components)

Khi nối các cạnh thỏa điều kiện OR trong đồ thị từng lớp, mỗi **thành phần liên thông** (tìm bằng DFS) được gán một `group_id` đại diện cho một nhóm mẫu vật (`specimen cluster`). Theo `Table 1`, `4,000` ảnh `MangoLeafBD` gom lại còn `2,554` nhóm (`1,446` ảnh tương đương `36.15%` là bản sao gần giống; riêng `Cutting_Weevil` có tỷ lệ trùng lặp tới `93.80%` và `Die_Back` là `81.00%`).

Em cũng lưu ý một giới hạn thực nghiệm: ngưỡng `HSV cosine ≥ 0.992` khá rộng và liên kết đơn (single-linkage) có thể bắc cầu nối nhầm hai lá khác nhau có tông màu giống nhau. Việc gộp hơi rộng giúp an toàn chống rò rỉ dữ liệu, nhưng làm kích thước các nhóm và các fold không đều nhau.

<!-- BEGIN illustration F04 -->
![Đồ thị giả lập với DFS và biểu đồ thanh số nhóm thật theo từng lớp bệnh.](../assets/vi/F04_specimen_graph_groups.png)

*Hình 4. Đồ thị ảnh giống nhau → thành phần liên thông = nhóm specimen; dữ liệu thật: 4,000 ảnh còn 2,554 nhóm (Table 1).*
<!-- END illustration F04 -->

## 5. Chia dữ liệu theo nhóm specimen (`StratifiedGroupKFold`)

Thay vì chia ngẫu nhiên (vốn làm rò rỉ `39.0%` các cụm đa ảnh sang tập test theo `Table 1`), em dùng `StratifiedGroupKFold(n_splits=5)` theo `group_id`: toàn bộ ảnh thuộc cùng một `group_id` chỉ nằm trong đúng một fold, nên tỷ lệ rò rỉ giữa train/val/test là `0.0%`.

- Trong [`audit.py`](../../../src/mango_edge_cv/audit.py) và [`manifest_MANGO_audited.csv`](../../../results/manifests/manifest_MANGO_audited.csv): Fold 0 (`717` ảnh) là `Test_Orig`, Fold 1 (`1,334` ảnh) là `Val_Orig`, và Folds 2–4 (`1,949` ảnh = `667 + 555 + 727`) là `Train_Orig`. *(`README.md` `Table 1` và `EXPERIMENTAL_RESULTS_V5.md` đã được đồng bộ về `1,949 / 1,334 / 717` — xem [`../../KNOWN_ISSUES.md`](../../KNOWN_ISSUES.md)).*
- **Thành phần nào học từ tập nào:** `StandardScaler`, `BlockPCACompressor` và các bộ phân loại Stage 1 / Stage 2 chỉ fit trên `Train_Orig`; nhiệt độ `T*` và ngưỡng cổng `τ` chỉ chọn trên `Val_Orig`; `Test_Orig` chỉ dùng để chấm điểm cuối cùng.

<!-- BEGIN illustration F05 -->
![So sánh random split và group split, kích thước năm fold, và bảng thành phần nào fit trên tập nào.](../assets/vi/F05_split_protocol_group_kfold.png)

*Hình 5. Random split gây rò rỉ (39.0%); StratifiedGroupKFold giữ mỗi nhóm trong một tập (0.0%); và bảng 'ai học từ tập nào'.*
<!-- replaces ../assets/vi/02_audit_split.svg (keep or remove the old reference) -->
<!-- END illustration F05 -->
