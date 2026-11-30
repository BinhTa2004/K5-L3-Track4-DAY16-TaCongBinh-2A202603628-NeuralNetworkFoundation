# Báo cáo Day 16 · Neural Network Foundation

**Học viên:** TaCongBinh · **Mã số:** 2A202603628 · **Seed:** 836654663 · **Mã phiên đã băm:** 351b05ab.

## 0. Kết quả

Final: **val 92,12%**, train 100,00%, macro-F1 **90,09%**; **1.070.635 tham số**. Có **18 lượt** trong `runs.csv`, 18/18 có dự đoán, cùng seed và `seed_offset=0`. Sai số dự đoán tuyệt đối trung bình **2,12 điểm phần trăm**, 12/18 lượt trong ±2 điểm. Có **12.630 dự đoán test**, khớp hoàn toàn với checkpoint đã lưu; **chưa biết accuracy test** vì không có nhãn.

## 1. Vì sao A học kém?

A đạt train 52,33%, val 44,57%; train loss **3,66268 → 2,04240**, val loss **3,58261 → 2,17728** vẫn giảm ở epoch 10: **underfit**. Gradient đầu/cuối **0,858**, chuẩn lớn nhất **0,916**, chưa cho thấy nổ/biến mất. Loss bước 0 hiển thị **3,75**, gần ln(43) ≈ 3,761: đầu ra/loss ban đầu hợp lý, chưa kiểm tra toàn bộ vòng cập nhật. Trên 16 ảnh, loss sau 200 bước là **1,8334** chưa chuẩn hoá và **0,0165** có chuẩn hoá: mạng học được tập nhỏ, thang đầu vào ảnh hưởng tốc độ tối ưu, chưa chứng minh tổng quát hoá.

HOG có mean các cột **0,019–0,318**, std **0,047–0,205**; màu có mean **0,267–0,390**, std **0,186–0,275**. Chỉ tính mean/std trên train để tránh rò rỉ dữ liệu. B chỉ bật chuẩn hoá, đạt **88,97%**, tăng khoảng **44,4 điểm** so với A, củng cố chẩn đoán.

## 2. Bảng thí nghiệm

| Mã | Tham chiếu | Thay đổi | Dự đoán (%) | Val (%) | Hiện tượng / bằng chứng |
|---|---|---|---:|---:|---|
| A | Khởi điểm | Cấu hình gốc | 50,00 | 44,57 | Underfit; hai loss còn giảm. |
| B | A | Chuẩn hoá | 88,00 | 88,97 | Tối ưu nhanh hơn rõ rệt. |
| C | B | Momentum 0,9 | 90,00 | 91,63 | Train 100%; val tăng so với B. |
| D | C | lr 0,001 | 85,00 | 88,91 | Chậm hơn C; kit chẩn đoán ổn. |
| E | C | Adam, giữ lr 0,01 | 85,00 | 87,75 | Overfit; val loss 1,4714 → 9,2842, không NaN. |
| F | C | Batch 1024 | 80,00 | 90,21 | Thấp hơn C, tốt hơn dự đoán 10,21 điểm. |
| F-lr | F | lr 0,05 | 88,00 | 91,65 | Tăng val so với F. |
| G | C | Hidden (512, 256) | 92,00 | 91,89 | Tăng nhẹ so với C. |
| H | G | 30 epoch | 91,50 | 92,12 | Val loss tăng nhẹ sau epoch 6; kit vẫn báo ổn. |
| M | C | 6 lớp 256, ReLU | 80,00 | 80,36 | Overfit; train 97,67%, val 80,36%. |
| M-sigmoid | M | Sigmoid | 5,40 | 5,43 | Không học được; gradient đầu/cuối 6,18×10⁻⁵. |
| M-tanh | M | Tanh | 85,00 | 85,79 | Học được nhưng overfit; train 100%. |
| I | C | Dropout 0,2 | 89,50 | 91,76 | Val tăng nhẹ; loss cuối 0,27203. |
| J | C | Weight decay 10⁻⁴ | 90,50 | 91,63 | Accuracy bằng C sau làm tròn. |
| K | C | Cosine scheduler | 90,00 | 91,60 | Chưa cải thiện so với C. |
| L | C | Input noise 0,05 | 90,00 | 91,50 | Chưa cải thiện so với C. |
| X | C | Weight decay 5×10⁻⁴ | 90,50 | 91,73 | Cải thiện nhỏ, chưa chứng minh ổn định. |
| final | H | Chạy lại nguyên cấu hình | 92,12 | 92,12 | Cùng seed, init hash và history với H. |

**Quy ước:** tag `M` là mạng ReLU sâu được gọi là “M-relu” trong lý do của M-sigmoid/M-tanh. Đối chiếu cấu hình cho thấy mỗi lượt khảo sát chỉ đổi một trường so với tham chiếu; final giữ nguyên H. Nhật ký và các dự đoán gốc được giữ nguyên.

### 2b. Ba hình trình chiếu

1. **[A — underfit](docs/assets/student/A-underfit.png):** train/val còn thấp, loss còn giảm; chuẩn hoá được kiểm tra riêng bằng B.
2. **[E — overfit / lỗi quá tự tin](docs/assets/student/E-overfit.png):** train 99,33%, val 87,75%; val loss tăng hơn 6 lần. Nếu thử tiếp, chỉ đổi lr từ E; chưa kết luận Adam kém nói chung.
3. **[M-sigmoid — gradient biến mất](docs/assets/student/M-sigmoid-gradients.png):** gradient đầu/cuối 6,18×10⁻⁵, val 5,43%; cùng kiến trúc, ReLU đạt 80,36% và tanh 85,79%.

## 3. Cấu hình cuối và lỗi theo lớp

MLP **1812 → 512 → 256 → 43**, ReLU; chuẩn hoá theo train; SGD, **lr 0,01**, **momentum 0,9**, **batch 128**, **30 epoch**. Không dropout, weight decay, scheduler, input noise hay label smoothing. B/C hỗ trợ lựa chọn chuẩn hoá/momentum; G/H kiểm tra kiến trúc/epoch. H có val cuối cao nhất trong danh sách lựa chọn. I/J/K/L/X được thử trên C, chưa kiểm tra tác động khi kết hợp với H.

Kiểm tra tái lập một lần bằng đúng cấu hình/seed trên **PyTorch 2.15.0+cpu** cho **toàn bộ trọng số khớp tuyệt đối**, sai khác lớn nhất **0**, cùng mean/std, init hash và dự đoán validation; lượt kiểm tra không ghi vào `runs.csv` hoặc thay checkpoint.

Ba lượt tốt nhất, không tính bản lặp final: **H 92,12%; G 91,89%; I 91,76%**. Ba lượt thấp nhất: **M-sigmoid 5,43%; A 44,57%; M 80,36%**.

Lớp yếu nhất **40 — Roundabout mandatory**: precision **0,571**, recall **0,133**, F1 **0,216**; đúng **4/30** ảnh val, có **210** ảnh train. Nhầm nhiều nhất sang **42 — End of no passing (>3.5 t), 7 ảnh**, tiếp theo lớp 8 với 5 ảnh và lớp 10 với 4 ảnh. Chưa đủ bằng chứng quy lỗi riêng cho số mẫu hoặc chi tiết mũi tên. STOP: precision **0,989**, recall **0,978**. Xem [các cặp nhầm final](docs/assets/student/final-confusions.png).

## 4. Điều tôi chưa chắc

Ba seed của C dao động **91,01–91,63%**, khoảng **0,62 điểm** theo hình đã lưu; không suy ra trực tiếp độ dao động của H. Chênh H–G khoảng 0,23 điểm chưa chứng minh cải thiện ổn định. H có val loss thấp nhất **0,28233 ở epoch 6**, cuối lượt **0,30640**; accuracy tốt nhất **92,24806% ở epoch 17**, nhưng checkpoint nộp là **epoch 30**. Validation đã được dùng nhiều lần; accuracy test chưa biết. Không lượt đã ghi nào phân kỳ hoặc chứng minh gradient nổ.

## 5. Nếu có thêm 30 phút

Lấy **H** làm mốc, chỉ thử **dropout 0,2**, giữ kiến trúc, lr, batch và epoch. Tôi dự đoán val khoảng **92,2%**, train loss cao hơn và mức tăng val loss cuối giảm. Đây là giả thuyết chưa chạy; nếu chênh lệch nằm trong nhiễu seed thì chưa coi là cải tiến được xác nhận.
