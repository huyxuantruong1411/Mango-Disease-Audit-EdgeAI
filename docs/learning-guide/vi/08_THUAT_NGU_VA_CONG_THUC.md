# 08. Thuật ngữ và Công thức Rút gọn

Dưới đây em tổng hợp ngắn gọn các thuật ngữ, ký hiệu và công thức cốt lõi để người đọc tra cứu nhanh khi đọc mã nguồn hoặc xem các chương trước.

## 1. Bảng thuật ngữ nhanh

| Thuật ngữ | Giải thích ngắn gọn trong ngữ cảnh dự án |
|---|---|
| **Specimen-identity leakage** | Rò rỉ mẫu vật: các ảnh xoay/zoom của cùng một chiếc lá nằm rải ở cả train và test, làm accuracy ảo. |
| **pHash-64** | Dấu vân tay cấu trúc `64` bit tạo từ khối DCT `8×8` trên ảnh xám `32×32`; trong `audit.py` so với trung vị của `49` hệ số `dct_mat[1:, 1:]`. |
| **Heuristic foreground segmentation** | Tách lá bằng quy tắc màu + Otsu + hình thái học (`segment_plant_organ_roi`), không dùng mạng học sâu. |
| **MAD (`σ̂_MAD`)** | Ước lượng độ lệch chuẩn nhiễu bền vững theo trung vị trị tuyệt đối phần dư bộ lọc trung vị `3×3`, chia `0.6745`. |
| **LBP `riu2`** | Local Binary Patterns bất biến xoay và đồng nhất: `256` mã 8 bit rút gọn qua bảng tra cứu về `10` bin. |
| **Shared-Sobel HOG** | Tính đạo hàm Sobel `3×3` một lần trên lưới `128×128`, sau đó đếm hướng ở `8×8` ô (`16×16` px), `9` bin, `49` khối `2×2` × `36` = `1,764` chiều. |
| **Block-PCA (`γ = 0.45`)** | Chỉ nén khối HOG (`1,764 → 64`), giữ nguyên `239` chiều màu-kết cấu-chất lượng, cân năng lượng RMS rồi ghép thành `303` chiều. |
| **Temperature Scaling (`T*`)** | Chia logit cho `T*` (`0.758`) trước `softmax` để hiệu chỉnh xác suất trên `Val_Orig` mà không đổi nhãn dự đoán. |
| **ECE / AURC** | ECE đo độ lệch khớp xác suất (`15` bin); AURC đo diện tích dưới đường cong rủi ro–độ phủ (càng thấp càng tốt). |
| **Canonical Leaf Pose** | Xoay lá sao cho trục chính PCA của tọa độ pixel mặt nạ nằm ngang (có bất định lật 180° trái/phải). |
| **Zero-shot vs. Transductive CORAL** | Zero-shot (`42.63%`): không đụng dữ liệu `MLDID` khi train/align. CORAL (`31.43%`): dùng đặc trưng không nhãn của `MLDID` để căn chỉnh hiệp phương sai (transductive). |

## 2. Công thức cốt lõi

- **Tiêu chí ghép cặp mẫu vật (`audit.py`):**

$$
(i, j) \in E_c \iff \big(d_{\text{Hamming}}(I_i, I_j) \le 6\big) \lor \big(s_{\text{cos}}(I_i, I_j) \ge 0.992\big)
$$

- **Bản đồ nổi bật tách lá (`preprocessing.py`):**

$$
S_{\text{roi}}(x, y) = \text{clip}\big(0.60 \cdot S_{\text{HSV}}(x, y) + 1.25 \cdot C^{\ast}(x, y),\; 0,\; 255\big)
$$

- **Cân bằng năng lượng Block-PCA (`models.py`):**

$$
\alpha_{\text{hog}} = 0.45 \cdot \frac{\text{RMS}(\tilde{\mathbf{X}}_{\text{ct}})}{\text{RMS}(\mathbf{Z}_{\text{hog}}) + 10^{-8}}, \qquad \mathbf{z} = \begin{bmatrix} \tilde{\mathbf{x}}_{\text{ct}} \\ \alpha_{\text{hog}}\mathbf{z}_{\text{hog}} \end{bmatrix} \in \mathbb{R}^{303}
$$

- **Cổng tin cậy hai giai đoạn (`τ = 0.65`, `models.py`):**

$$
P_{\text{final}}(y \mid \mathbf{z}) = \begin{cases}
P_1(y \mid \mathbf{z}) & \text{nếu } \max_c P_1(y = c \mid \mathbf{z}) \ge 0.65, \\
0.30\,P_1(y \mid \mathbf{z}) + 0.70\,P_2(y \mid \mathbf{z}) & \text{ngược lại.}
\end{cases}
$$
