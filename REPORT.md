# Báo cáo Day 16 · Buổi 1 Track 4 (1 trang)

**Mã số:** `2A202603735` · **Mã phiên (tag):** `351b05ab` · **Seed (in từ `set_student`):** `1688849783`

## 0. Kết quả
- **Accuracy val của bản nộp (`final`):** **93.41%** (train 100.00%, macro-F1 **90.18%**, biển STOP lớp 14 đạt precision **1.00** / recall **1.00**).
- **Số lần chạy trong `runs.csv`:** 35 lần chạy (100% có dự đoán `L.predict` trước khi chạy; sai số tuyệt đối trung bình **0.74 điểm %**).
- **Số tham số mô hình:** `1,070,635` tham số (≤ 2.000.000 tham số theo quy định).

## 1. Vì sao bản khởi điểm (thí nghiệm A) học kém?
- **Kết quả thí nghiệm A:** train **51.13%**, val **44.47%** (chênh +6.7 điểm), đường cong loss còn đang đi xuống → **underfit** nặng; gradient ổn định (`lớp đầu / lớp cuối = 0.837`, lớn nhất `0.907`).
- **Phép kiểm 1 (`check_step0`):** `loss bước 0 = 3.78`, rất khớp $\ln(43) \approx 3.76$ → **loại trừ** lỗi khởi tạo trọng số quá lớn/nhỏ, lỗi hàm cross-entropy và lỗi gán nhãn.
- **Phép kiểm 2 (`overfit_one_batch`, 16 ảnh, 200 bước):**
  - Cấu hình A (chưa chuẩn hoá): bước 0 = `3.7901` → bước 50 = `3.4445` → bước 199 = `1.8483` (giảm rất chậm, chưa về gần 0).
  - Cấu hình A + `normalize=True`: bước 0 = `3.8344` → bước 50 = `0.1898` → bước 199 = `0.0168` (gần 0).
  - → **Loại trừ** lỗi vòng lặp huấn luyện/lan truyền ngược; xác nhận nguyên nhân nằm ở **thang đo đầu vào chưa chuẩn hoá**.
- **Thống kê đặc trưng (`feature_stats`):** HOG (1764 cột) có trung bình `0.019…0.318`, độ lệch chuẩn `0.047…0.205`; màu (48 cột) có trung bình `0.267…0.390`, độ lệch chuẩn `0.186…0.275`. Mọi cột đều không âm, không căn giữa quanh 0 và chênh lệch độ rộng nhiều lần khiến bề mặt loss bị kéo dẹt.
- **Kiểm chứng trước/sau (B so với A):** Chỉ bật `normalize=True` (mean/std tính riêng trên train để tránh rò rỉ dữ liệu), val nhảy từ **44.47% → 89.20%** (**+44.73 điểm %**), train từ **51.13% → 97.60%**.

## 2. Bảng thí nghiệm (mỗi lần chỉ đổi một thứ)
| Mã | Lượt tham chiếu | Tham số thay đổi | Dự đoán val (%) | Kết quả val (%) | Hiện tượng | Vì sao |
|---|---|---|---:|---:|---|---|
| A | Khởi điểm | `CONFIG_A` | 45.0 | 44.47 | Underfit | Đầu vào chưa chuẩn hoá, SGD không momentum, học quá chậm |
| B | A | `normalize=True` | 88.0 | 89.20 | Ổn | Chuẩn hoá z-score căn giữa quanh 0, bề mặt loss tròn hơn, hội tụ nhanh |
| C | B | `momentum=0.9` | 91.0 | 91.27 | Ổn | Tích luỹ vận tốc theo hướng gradient ổn định, vượt vùng phẳng nhanh hơn |
| D1 | C | `lr=1e-4` | 52.0 | 52.30 | Underfit | Bước học quá nhỏ nên 10 epoch không đủ hội tụ |
| D2 | C | `lr=1e-3` | 89.0 | 89.07 | Ổn | Học ổn định nhưng chậm hơn `lr=0.01` trong 10 epoch |
| D3 | C | `lr=0.1` | 86.0 | 85.12 | Overfit | Bước học lớn với momentum=0.9 gây dao động mạnh, giảm tổng quát hoá |
| D4 | C | `lr=0.5` | 20.0 | 22.04 | Phân kỳ / Grad nổ | Bước nhảy vượt đáy loss, gradient nổ (`4.38e+18`), loss thành NaN |
| E1 | C | `optimizer="adam"` | 86.0 | 85.76 | Overfit | `lr=0.01` quá lớn cho Adam (chuẩn hoá bước theo phương sai gradient) |
| E2 | C | `optimizer="adamw"` | 86.0 | 85.76 | Overfit | Tương tự Adam khi giữ `lr=0.01` |
| E3 | C | `optimizer="rmsprop"` | 87.0 | 86.90 | Overfit / Grad nổ | `lr=0.01` quá lớn cho RMSProp (grad max `222`) |
| E-lr | E2 | `lr=1e-3` | 91.5 | 91.37 | Ổn | Đúng vùng lr của AdamW, hội tụ mượt và vượt C |
| F1 | C | `batch_size=32` | 91.5 | 91.65 | Ổn | Nhiều bước cập nhật hơn + nhiễu mini-batch giúp tổng quát hoá nhẹ |
| F2 | C | `batch_size=512` | 90.8 | 90.93 | Ổn | Ít bước cập nhật hơn 4 lần mỗi epoch với cùng `lr=0.01` |
| F-lr | F2 | `lr=0.03` | 91.4 | 91.45 | Ổn | Tăng lr tương xứng với batch lớn giúp khôi phục tốc độ hội tụ |
| G1 | C | `hidden=(64,)` | 90.3 | 90.16 | Ổn | Giảm dung lượng mạng nên học kém hơn cho bài toán 43 lớp |
| G2 | C | `hidden=(512, 256)` | 92.0 | 92.12 | Ổn | Tăng độ rộng & sâu giúp biểu diễn ranh giới phức tạp tốt hơn |
| H1 | G2 | `epochs=30` | 92.2 | 92.22 | Ổn | Train đã 100%, tăng epoch chỉ cải thiện rất nhẹ |
| H2 | G2 | `epochs=50` | 92.2 | 92.30 | Overfit | Train bão hoà 100%, val loss tăng trở lại vì thiếu điều chuẩn |
| M-relu | C | `hidden=(256,)*6` | 84.0 | 82.64 | Overfit | Mạng 6 lớp không điều chuẩn/BN khó tối ưu và overfit mạnh |
| M-tanh | M-relu | `activation="tanh"` | 87.0 | 87.42 | Overfit | Đầu ra tanh đối xứng quanh 0, ổn hơn ReLU sâu mặc định nhưng vẫn overfit |
| M-sigmoid | M-relu | `activation="sigmoid"` | 5.4 | 4.65 | Không học / Grad biến mất | Tỉ số grad đầu/cuối = `6.07e-05` do tích đạo hàm $\le 0.25^6$ |
| I | C | `dropout=0.4` | 92.0 | 92.20 | Ổn | Tắt ngẫu nhiên 40% nơ-ron chống đồng thích nghi, giảm overfit rõ (+0.93%) |
| J | C | `weight_decay=5e-4` | 91.4 | 91.37 | Ổn | Phạt trọng số lớn giúp ổn định nhẹ |
| K | C | `scheduler="cosine"` | 91.5 | 91.37 | Ổn | Hạ dần lr về cuối giúp hội tụ mịn quanh đáy loss |
| L1 | C | `input_noise=0.1` | 91.4 | 91.29 | Ổn | Nhiễu Gaussian nhẹ trên đặc trưng giúp tăng độ bền vững |
| L2 | C | `label_smoothing=0.1` | 91.6 | 91.55 | Ổn | Giảm quá tự tin của mô hình trên nhãn cứng |
| X1 | E-lr | `hidden=(512, 256)` | 92.2 | 91.65 | Ổn | Mở rộng dung lượng trên nền AdamW `lr=1e-3` |
| X2 | X1 | `dropout=0.4` | 92.8 | 88.99 | Ổn | Dropout mạnh trên mạng rộng cần nhiều hơn 10 epoch để hội tụ đủ |
| X3 | X2 | `weight_decay=1e-2` | 93.0 | 90.16 | Ổn | Weight decay tách rời của AdamW giúp điều chuẩn tốt hơn (+1.17%) |
| X4 | X3 | `epochs=25` | 93.1 | 90.75 | Ổn | Tăng epoch giúp mạng có dropout=0.4 tiếp tục hội tụ |
| X5 | X4 | `scheduler="cosine"` | 93.3 | 92.45 | Ổn | Lịch cosine giảm dần lr giúp bám đáy phẳng, tăng vọt +1.70% |
| X6 | X5 | `input_noise=0.1` | 93.3 | 92.04 | Ổn | Nhiễu đầu vào 0.1 làm giảm nhẹ val đơn lẻ nhưng bổ trợ cho X7 |
| X7 | X6 | `label_smoothing=0.05` | 93.4 | 93.41 | Ổn | Kết hợp đầy đủ điều chuẩn + lịch cosine + làm mềm nhãn đạt đỉnh **93.41%** |
| final | X7 | Chạy lại (`seed_offset=0`) | 93.4 | **93.41** | Ổn | Tái lập chính xác 100% cấu hình X7 để đóng gói `submission/model.pt` |

### 2b. Ba hình đã chọn để trình chiếu
1. **Hình 1 — Underfit (`L.viz.compare(tags=["A", "B", "C"])`):** *Thấy gì:* A có val chỉ 44.5%, đường cong đi lên rất chậm; B nhảy vọt lên 89.2% và C đạt 91.3%. *Vì sao:* Đầu vào HOG+màu chưa chuẩn hoá khiến bề mặt loss dẹt và SGD không momentum di chuyển chậm. *Đổi gì:* Bật `normalize=True` và thêm `momentum=0.9`.
2. **Hình 2 — Overfit (`L.viz.curves(rH2)`):** *Thấy gì:* Train đạt 100% sớm nhưng `val_loss` tăng trở lại ở nửa sau 50 epoch. *Vì sao:* Mạng `(512, 256)` có dung lượng lớn, học thuộc nhiễu tập train khi không có điều chuẩn. *Đổi gì:* Thêm `dropout=0.4`, `weight_decay=1e-2`, `input_noise=0.1`, `label_smoothing=0.05` và lịch `cosine`.
3. **Hình 3 — Gradient nổ & biến mất (`L.viz.gradients(rD4)` và `L.viz.gradients(rM_sig)`):** *Thấy gì:* Ở `D4` (`lr=0.5`), chuẩn gradient tăng vọt lên `4.38e+18` rồi NaN; ở `M-sigmoid` (6 lớp sigmoid), gradient lớp đầu nhỏ hơn lớp cuối `6.07e-05` lần và val chỉ 4.7%. *Vì sao:* `lr` quá lớn gây bước nhảy vượt đáy; còn tích đạo hàm sigmoid $\le 0.25^6$ làm triệt tiêu gradient. *Đổi gì:* Giảm `lr` đúng thang và dùng `ReLU` (hoặc khởi tạo He/Xavier, BatchNorm, skip connection).

## 3. Cấu hình cuối
- **Cấu hình `final` (`X7`):** `hidden=(512, 256)`, `activation="relu"`, `optimizer="adamw"`, `lr=1e-3`, `weight_decay=1e-2`, `batch_size=128`, `epochs=25`, `dropout=0.4`, `normalize=True`, `scheduler="cosine"`, `input_noise=0.1`, `label_smoothing=0.05`.
- **Lý do chọn từng kỹ thuật ngoài bài giảng (bậc Boss+):**
  - `AdamW` + `weight_decay=1e-2`: tách rời weight decay khỏi bước cập nhật thích nghi của Adam, điều chuẩn trọng số hiệu quả hơn L2 thông thường.
  - `scheduler="cosine"`: giảm learning rate mượt theo hàm cosin ở nửa sau 25 epoch giúp mô hình thoát dao động và hội tụ vào cực tiểu phẳng hơn (+1.70% ở X5).
  - `input_noise=0.1` + `label_smoothing=0.05`: đóng vai trò tăng cường dữ liệu trên không gian đặc trưng và ngăn mô hình quá tự tin vào nhãn cứng, đưa val từ 92.04% lên **93.41%**.
- **Phân tích theo lớp:** Biển **STOP (lớp 14)** đạt precision 1.00, recall 1.00. Lớp yếu nhất là **lớp 40 (`Roundabout mandatory`, F1 0.00)** hay nhầm sang `Speed limit 30`/`No passing` và **lớp 37 (`Go straight or left`, F1 0.29)** nhầm 25/30 ảnh sang `Ahead only` do ít mẫu train (120–210 ảnh), hình dạng gần giống nhau ở 32×32 và chia val theo khối 30 ảnh cùng một biển.
- **3 lần chạy tốt nhất:** `final` (93.41%), `X7` (93.41%), `X5` (92.45%).
- **3 lần chạy tệ nhất:** `M-sigmoid` (4.65%), `D4` (22.04%), `A` (44.47%).

## 4. Điều tôi KHÔNG chắc
- **Nhiễu theo seed:** Ô xổ số seed cho thấy chỉ đổi `seed_offset` (0, 1, 2) trên cùng một cấu hình đã làm val dao động vài phần trăm (cỡ 0.2–0.5+ điểm). Vì vậy, các chênh lệch nhỏ hơn khoảng này giữa hai cấu hình (như giữa X5 và X6, hay giữa C và J/K) có thể mang yếu tố ngẫu nhiên của seed.
- **Giới hạn của tập `val`:** Tập `val` chỉ có 3.870 ảnh chia theo khối 30 ảnh; với các lớp hiếm như lớp 40 hoặc 37, cả tập `val` chỉ gồm đúng 1 khối (30 ảnh của 1 biển duy nhất), nên độ chính xác của lớp đó trên `val` biến động mạnh và chưa chắc phản ánh đầy đủ phân phối `test`.
- **Điều chưa thử:** Chưa thử tổ hợp nhiều mức `dropout` (0.3–0.5) kết hợp `epochs=35–40` với `onecycle` trên `AdamW`, chưa thử lấy trung bình đa seed (ensemble không nằm trong khuôn khổ 1 checkpoint đơn), và chưa thử cân bằng trọng số lớp (class-weighted loss) cho các lớp hiếm như lớp 40 và 37.

## 5. Nếu có thêm 30 phút, tôi sẽ thử gì và dự đoán kết quả
- **Thử nghiệm 1:** Từ `X7`, giữ nguyên các tham số khác và tăng `epochs` từ `25` lên `35` với `scheduler="cosine"` để mô hình có `dropout=0.4` + `input_noise=0.1` tận dụng hết chu kỳ làm nguội learning rate. **Dự đoán:** val ≈ **93.6% – 93.8%** (+0.2 đến +0.4 điểm).
- **Thử nghiệm 2:** Từ `X7`, thử `hidden=(768, 384)` (~1.70M tham số, vẫn ≤ 2M) kết hợp `dropout=0.45` (tách thành 2 bước đổi từng tham số một). **Dự đoán:** val ≈ **93.5% – 93.7%**, có thể cải thiện nhẹ các lớp khó nhưng chạy lâu hơn gấp đôi trên CPU.
