# Báo cáo Day 16 · Buổi 1 Track 4 (1 trang)

**Mã số:** `2A202603776` · **Phiên:** `351b05ab` · **Seed (in từ `set_student`):** `1531273515`

## 0. Kết quả
- Accuracy `val` của bản nộp (`final`, `seed_offset=0`): **92.38%** (`train = 100.0%`, `macro-F1 = 90.94%`, `STOP` lớp 14: `precision = 1.00`, `recall = 0.98`).
- Số lần chạy trong `runs.csv`: **70** dòng (gồm **34** cấu hình/thí nghiệm riêng biệt, bao gồm `final`).

## 1. Vì sao bản khởi điểm (thí nghiệm A) học kém?
- **Quan sát ở A:** `train = 51.63%`, `val = 44.86%` (1736 đúng / 2134 sai, `train - val = +6.8 điểm`). Cả `train loss` (`3.65 → 2.00`) và `val loss` (`3.55 → 2.15`) đều còn giảm dốc ở epoch 10 → **underfit** nặng; trong khi gradient hoàn toàn bình thường (`lớp đầu / lớp cuối = 0.856`, lớn nhất `0.926`).
- **Phép kiểm 1 (`check_step0`):** Loss bước 0 = **3.76**, khớp hoàn toàn `ln(43) = 3.76` (xác suất đồng đều `1/43` cho 43 lớp). **Loại trừ:** sai hàm loss, sai số lớp đầu ra, sai nhãn hoặc khởi tạo trọng số quá lớn gây bão hoà ngay bước đầu.
- **Phép kiểm 2 (`overfit_one_batch`, 16 ảnh, 200 bước):** Cấu hình A chỉ giảm loss chậm từ `3.7403 → 3.1131` (bước 50) → `1.4305` (bước 199), không học thuộc được. Giữ nguyên mọi thứ nhưng bật `normalize=True`, loss tụt rất nhanh `3.6502 → 0.1254` (bước 50) → `0.0146` (bước 199). **Loại trừ:** lỗi code huấn luyện/backprop và lỗi thiếu dung lượng mạng.
- **Thống kê đặc trưng (`feature_stats`):** `HOG` (1764 cột) có `mean` `0.019…0.318`, `std` `0.047…0.205`; `màu` (48 cột) có `mean` `0.267…0.390`, `std` `0.186…0.275`. Toàn bộ đặc trưng đều dương (không đối xứng quanh 0) và `std` rất nhỏ, lệch gần 6 lần giữa các cột → bề mặt loss bị kéo dẹt, SGD (`lr=0.01`) bước cập nhật quá chậm.
- **Kiểm chứng B so với A:** Chỉ bật `normalize=True` kéo `val` từ **44.86% → 89.22%** (`+44.36 điểm`), `train` từ `51.63% → 97.70%`, khẳng định nguyên nhân chính của A là thang đo đầu vào chưa chuẩn hoá.

## 2. Bảng thí nghiệm (mỗi lần chỉ đổi một thứ)
| Mã | Lượt tham chiếu | Tham số thay đổi | Dự đoán val (%) | Kết quả val (%) | Hiện tượng | Vì sao |
|---|---|---|---:|---:|---|---|
| **A** | Khởi điểm | `CONFIG_A` (`normalize=False`, `sgd`, `lr=0.01`) | 60.0 | **44.86** | Underfit | Đầu vào chưa chuẩn hoá, `std` nhỏ → SGD học quá chậm |
| **B** | A | `normalize=True` | 71.0 | **89.22** | Ổn | Z-score đưa mọi cột về mean 0, std 1 → bề mặt loss đẹp hơn |
| **C** | B | `momentum=0.9` | 88.0 | **91.71** | Ổn / hơi overfit | Quán tính giúp tăng tốc và làm mượt đường đi (`train` lên `100%`) |
| **D1** | C | `lr=1e-4` | 90.0 | **53.51** | Underfit nặng | `lr` quá nhỏ, 10 epoch không kịp hội tụ (`val_loss = 1.99`) |
| **D2** | C | `lr=1e-3` | 91.0 | **88.89** | Underfit nhẹ | Học chậm hơn C (`val_loss = 0.44` vẫn đang giảm ở epoch 10) |
| **D3** | C | `lr=0.01` | 92.0 | **91.71** | Ổn (vùng tốt) | Trùng cấu hình C, `val_loss` thấp nhất `0.28` ở epoch 9 |
| **D4** | C | `lr=0.1` | 88.0 | **82.69** | Dao động / kém | `lr` quá lớn, `val_loss` vọt lên `14.48` ở epoch 10 |
| **D5** | C | `lr=0.5` | 80.0 | **27.31** | **Phân kỳ (NaN)** | `lr` vượt ngưỡng ổn định, gradient nổ và loss thành `inf`/`NaN` |
| **E1** | C | `optimizer="adam"` (giữ `lr=0.01`) | 85.0 | **87.34** | Kém hơn / quá bước | `lr=0.01` lớn gấp ~10 lần mức chuẩn của Adam (`val_loss` tăng `1.48 → 8.92`) |
| **E2** | C | `optimizer="adamw"` (giữ `lr=0.01`) | 82.0 | **87.34** | Kém hơn / quá bước | Tương tự Adam khi `weight_decay=0` và `lr=0.01` quá lớn |
| **E3** | C | `optimizer="rmsprop"` (giữ `lr=0.01`) | 81.0 | **87.03** | Dao động mạnh | `lr=0.01` quá lớn với RMSProp (`val_loss` vọt tới `980.4`) |
| **F1** | C | `batch_size=16` | 84.0 | **91.76** | Ổn | Nhiều bước cập nhật mỗi epoch, nhiễu gradient nhỏ giúp tổng quát hoá nhẹ |
| **F2** | C | `batch_size=1024` | 85.0 | **89.90** | Học chậm hơn | Số bước cập nhật giảm 8 lần ở cùng `lr=0.01` (`train 98.2%`) |
| **F-lr** | F2 (`bs=1024`) | `lr=0.1` | 80.0 | **91.83** | Ổn | Batch lớn chịu được và cần `lr` lớn hơn → đuổi kịp và vượt `bs=128` |
| **G1** | C | `hidden=(64,)` | 92.0 | **90.41** | Dung lượng hẹp hơn | Mạng nhỏ hơn nên `val` giảm `-1.3` điểm so với `(128,)` |
| **G2** | C | `hidden=(512, 256)` | 92.0 | **91.58** | Ổn / hơi overfit | Mạng sâu rộng hơn đạt `train 100%`, `val` gần tương đương C |
| **G3** | C | `hidden=(1024, 512, 256)` | 92.0 | **90.47** | Overfit | Quá nhiều tham số (>2M, không dùng nộp), `val_loss` tăng từ epoch 3 (`0.34 → 0.37`) |
| **H** | G3 | `epochs=30` | 92.0 | **90.52** | **Overfit rõ** | `train` giữ `100%`, `val_loss` chạm đáy `0.34` ở epoch 3 rồi tăng lên `0.41` ở epoch 30 |
| **M1** | C | 6 lớp `(256,)*6`, `relu` | 80.0 | **82.38** | Overfit | Mạng sâu khó tối ưu hơn (`train - val = +15.6 điểm`), gradient vẫn ổn (`1.42`) |
| **M2** | M1 | `activation="sigmoid"` | 80.0 | **5.43** | **Gradient biến mất** | Tỉ số gradient `6.66e-05`; `val` bằng mức đoán lớp đông nhất (`5.4%`) |
| **M3** | M1 | `activation="tanh"` | 80.0 | **87.91** | Overfit | `tanh'(0)=1` nên gradient ổn (`3.93`), học tốt hơn sigmoid rất nhiều |
| **I1** | C | `dropout=0.2` | 80.0 | **91.83** | Ổn | Giảm overfit nhẹ (`+0.12 điểm` so với C) |
| **I2** | C | `dropout=0.4` | 80.0 | **92.38** | **Ổn (tốt nhất)** | Tắt ngẫu nhiên 40% nơ-ron buộc mạng học đặc trưng bền vững (`+0.67 điểm`) |
| **I3** | C | `dropout=0.5` | 80.0 | **92.35** | Ổn | Hiệu quả tương đương `dropout=0.4` (`val_loss = 0.28`) |
| **J1–J3** | C | `weight_decay = 1e-5 / 1e-4 / 1e-3` | 80.0 | **91.65 / 91.76 / 91.78** | Ổn | Phạt L2 mức nhỏ chỉ cải thiện rất nhẹ (`+0.07 điểm` ở `1e-3`) |
| **K1–K2** | C | `scheduler = "cosine" / "onecycle"` | 80.0 | **91.50 / 91.45** | Ổn | Giảm `lr` sớm trong chỉ 10 epoch làm `val` thấp hơn C một chút |
| **L** | C | `input_noise=0.05` | 80.0 | **91.94** | Ổn | Thêm nhiễu Gaussian nhẹ vào đầu vào giúp tổng quát hoá (`+0.23 điểm`) |
| **X** | I3 (`drop=0.5`) | `input_noise=0.05` | 80.0 | **91.76** | Điều chuẩn hơi quá tay | Kết hợp `dropout=0.5` + `input_noise=0.05` trong 10 epoch làm giảm nhẹ `-0.59 điểm` |
| **final** | I2 (`drop=0.4`) | Chạy lại với `seed_offset=0` | 93.0 | **92.38** | Ổn | Tái lập chính xác 100% lượt I2, đạt chuẩn đóng gói (`val > 90%`) |

### 2b. Ba hình đã chọn để trình chiếu
1. **Underfit — Thí nghiệm A (`L.viz.curves(rA)`):** *Thấy gì:* `train 51.6%`, `val 44.9%`, cả hai đường loss vẫn đang đi xuống dốc ở epoch 10. *Vì sao:* Đặc trưng đầu vào chưa chuẩn hoá (`std` HOG nhỏ và không đều) khiến SGD bước quá nhỏ. *Đổi gì để sửa:* Bật `normalize=True` (thí nghiệm B nhảy lên `89.22%`).
2. **Phân kỳ / Gradient nổ — Thí nghiệm D với `lr=0.5` (`L.viz.curves` & `L.viz.gradients`):** *Thấy gì:* `diverged=1`, `val` sập còn `27.31%`, loss vọt thành `inf`/`NaN`. *Vì sao:* Learning rate quá lớn làm mỗi bước cập nhật nhảy vọt khỏi vùng lõm của hàm loss. *Đổi gì để sửa:* Giảm `lr` về vùng ổn định `0.01` (`val` đạt `91.71%`).
3. **Gradient biến mất — Thí nghiệm M với 6 lớp ẩn `sigmoid` (`L.viz.gradients`):** *Thấy gì:* Các đường độ lớn gradient tách bậc rõ rệt, tỉ số `lớp đầu / lớp cuối = 6.66e-05` và `val = 5.43%` (ngang đoán lớp đông nhất). *Vì sao:* Đạo hàm cực đại của sigmoid chỉ `0.25`, nhân dây chuyền qua 6 lớp làm gradient lớp đầu tiêu biến. *Đổi gì để sửa:* Đổi sang `ReLU`/`tanh`, kết hợp khởi tạo He/Xavier (như bảng `std_qua_cac_lop` cho thấy He giữ `std` ổn định `0.823 → 0.688` qua 10 lớp ReLU), BatchNorm hoặc skip connection.

*(Ngoài ra, thí nghiệm **H** `epochs=30` cũng minh hoạ hiện tượng **overfit**: `train = 100%` nhưng `val_loss` tăng từ `0.34` ở epoch 3 lên `0.41` ở epoch 30, khắc phục bằng `dropout=0.4` ở I.)*

## 3. Cấu hình cuối
- **Cấu hình nộp (`submission/config.json`):** `hidden=(128,)`, `activation="relu"`, `optimizer="sgd"`, `lr=0.01`, `momentum=0.9`, `batch_size=128`, `epochs=10`, `dropout=0.4`, `normalize=True`, `weight_decay=0.0`, `scheduler=None`, `input_noise=0.0`, `label_smoothing=0.0` (~237k tham số, nhỏ hơn rất nhiều giới hạn 2 triệu).
- **Lý do chọn từng thành phần:** `normalize=True` giải quyết nút thắt lớn nhất (`+44.4 điểm`); `momentum=0.9` + `lr=0.01` với `sgd` hội tụ nhanh và ổn định (`91.71%`); `hidden=(128,)` gọn nhẹ, ít overfit hơn mạng rất sâu/rộng ở cùng số epoch; `dropout=0.4` mang lại mức tăng `val` cao nhất (`92.38%`) và giữ `val_loss` thấp (`0.27`).
- **Phân tích lỗi theo lớp (`rFinal`):** `accuracy = 92.38%`, `macro-F1 = 90.94%`, biển `STOP` (lớp 14) đạt `precision = 1.00`, `recall = 0.98`. Lớp yếu nhất là lớp 40 `Roundabout mandatory` (`F1 = 0.33`, `recall = 0.20`, nhầm rải rác sang nhiều biển tròn) và lớp 37 `Go straight or left` (`F1 = 0.60`, `recall = 0.43`, 17/30 ảnh sai nhầm sang `Ahead only`) do kết hợp ít dữ liệu train (`120–210` ảnh, chỉ 1 khối 30 ảnh ở `val`) và hình dạng/màu rất giống nhau ở độ phân giải 32×32.
- **3 lần chạy tốt nhất (theo `val`, không tính lặp `final`):**
  1. `I` (`dropout=0.4`): **92.38%**
  2. `I` (`dropout=0.5`): **92.35%**
  3. `L` (`input_noise=0.05`): **91.94%** *(kế tiếp là `F-lr` với `bs=1024, lr=0.1`: `91.83%`)*
- **3 lần chạy tệ nhất (theo `val`):**
  1. `M` (`6 lớp sigmoid`): **5.43%** (gradient biến mất)
  2. `D` (`lr=0.5`): **27.31%** (phân kỳ / NaN)
  3. `A` (khởi điểm, `normalize=False`): **44.86%** (underfit nặng)

## 4. Điều tôi KHÔNG chắc
- **Nhiễu theo seed:** Chạy xổ số 3 seed (`seed_offset` 0, 1, 2) trên cấu hình `rI` (`dropout=0.5`) cho `val` dao động từ **91.58% → 92.35% (chênh 0.78 điểm)**. Vì khoảng dao động này lớn hơn chênh lệch giữa các cấu hình top (`91.71%` đến `92.38%`), tôi chưa chắc chắn tuyệt đối cấu hình `dropout=0.4` thật sự vượt trội `dropout=0.5` hay `input_noise=0.05` trên tập test ẩn.
- **Giới hạn của tập `val`:** Tập `val` (3.870 ảnh) được chia theo khối 30 ảnh; nhiều lớp hiếm như lớp 40 và lớp 37 chỉ có đúng **1 khối 30 ảnh**, nên chất lượng riêng của khối đó (tối, mờ, góc nghiêng) ảnh hưởng mạnh tới recall và F1.
- **Sai lệch dự đoán và điều chưa thử:** Theo ô đánh giá dự đoán, sai lệch trung bình là `-1.0 điểm` (hơi đoán cao hơn thực tế), bất ngờ lớn nhất là `M` (`sigmoid`, đoán `80.0%` nhưng ra `5.4%`). Ngoài ra tôi chưa dò lại `lr` riêng cho `Adam`/`AdamW`, chưa thử `label_smoothing`, và chưa thử tăng `epochs` (20–30) kết hợp `dropout=0.4` + `scheduler`.

## 5. Nếu có thêm 30 phút, tôi sẽ thử gì và dự đoán kết quả
1. **Dò `lr` riêng cho `AdamW` (mốc E2, giảm `lr` từ `0.01` xuống `1e-3` và `3e-4`):** Dự đoán `val` tăng từ `87.34%` lên khoảng **91.5–92.5%** vì khắc phục được lỗi quá bước.
2. **Tăng `epochs` từ `10` lên `25–30` kết hợp `scheduler="cosine"` trên mốc `I2` (`dropout=0.4`)** (mỗi bước đổi 1 tham số): Với `dropout=0.4` đang kìm overfit, cho mạng thêm epoch để học kỹ hơn và hạ dần `lr` về cuối có thể kéo `val` lên khoảng **92.5–93.2%**.
3. **Thử `label_smoothing=0.05` hoặc mở rộng `hidden=(512, 256)` trên mốc có `dropout=0.4`:** Mạng rộng hơn có dung lượng phân tách các cặp biển gần giống nhau tốt hơn khi đã có `dropout` chặn overfit; dự đoán `val` đạt quanh **92.8–93.5%**.
