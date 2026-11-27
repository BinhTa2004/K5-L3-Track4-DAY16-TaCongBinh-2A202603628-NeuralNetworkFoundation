# Mở rộng tuỳ chọn: MLP cho tay máy và xe tự hành

Không chấm điểm, không cần dữ liệu GTSRB. Chỉ dùng `numpy`, `torch`, `matplotlib` có sẵn trong `requirements.txt`.

| Notebook | Nội dung | Thời gian (CPU) |
|---|---|---|
| `robot_car_mlp.ipynb` | MLP học IK tay máy 2 khớp (lỗi trung bình hai nghiệm) và bicycle model (lỗi ngoại suy vận tốc) | ~5 s |
| `advanced_mdn_hybrid.ipynb` | Sửa hai lỗi trên: MDN cho IK, mô hình lai vật lý cho xe | ~15 s |

Sai số IK đo ở **vị trí đầu tay qua FK**, không chỉ sai số góc. Tất cả là mô phỏng động học đơn giản; kết quả không nói gì về robot hay xe thật. Kiểm tra lại các trích dẫn trong ô *Đọc thêm* trước khi dùng trong báo cáo.
