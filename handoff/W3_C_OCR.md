# Hoài Anh — kết quả huấn luyện OCR, 12/12/2026

Checkpoint grayscale ở epoch 17 đạt cả hai mục tiêu OCR trên GT dev. Đã nạp lại checkpoint và đối chiếu dự đoán của cả 500 crop. Cần detector và checkpoint của B để đo OCR trên predicted crop và độ chính xác end-to-end trên ảnh gốc.

| Cấu hình | Epoch được chọn | Lỗi ký tự / 3.500 | CER | Đúng trọn biển / 500 |
| --- | ---: | ---: | ---: | ---: |
| Grayscale | 17 | 94 | 2,69% | 438 (87,6%) |
| CLAHE clip 2, tile 8×8 | 40 | 374 | 10,69% | 260 (52,0%) |
| Mục tiêu tuần 3 | | | ≤20% | ≥55% |

## Dữ liệu và lần chạy

Kaggle `minh3m25/alpr-train-dev-v1/versions/1`, 5.000 GT train và 500 GT dev. Đã đối chiếu ID theo manifest và SHA256 của 5.500 crop. Chọn checkpoint bằng micro-CER dev. Tất cả lần chạy dùng seed 42. Đã chạy pilot 1.000/200 trong 2 epoch trước khi train đầy đủ.

Hai baseline dùng khởi tạo PyTorch mặc định cùng đạt CER 73,43%, exact 0%. Chỉ đổi khởi tạo trước khi thêm batch normalization vẫn chưa đạt mục tiêu. Hai cấu hình trong bảng dùng cùng cách khởi tạo He, blank bias 5 và batch normalization ở bốn block CNN. Khi xuất checkpoint, mean/variance và hệ số chuẩn hóa được gộp vào trọng số convolution. BiLSTM 2 tầng hidden 128 mỗi chiều và greedy CTC dùng cùng charset, blank 0, T=40.

## Tái lập và artifact

[Lệnh train và hướng dẫn Kaggle](../src/alpr/recognition/README.md). Local đã chạy bằng Python 3.12.6, PyTorch 2.7.1+cu118, CUDA 11.8, NumPy 2.3.4, Pillow 12.3.0 và OpenCV 4.12.0 trên RTX 4060 Laptop 8 GiB. Grayscale dừng ở epoch 22 theo patience 5. CLAHE chạy hết 40 epoch.

Thư mục local `D:/DeepLearning_project/ocr-grayscale-bn/` chứa `best.pt`, `best.sha256`, `model-manifest.json`, `config.json`, `history.jsonl`, `dev-predictions.csv` và `smoke20.json`. SHA256 checkpoint được chọn là `ff1d38e0040d23aec53a2f952d8ea12b7ecdb7ccfe9787296ea927ddac4c84be`. Kết quả CLAHE nằm trong `D:/DeepLearning_project/ocr-clahe-bn/`.

Pipeline nhận pixel RGB qua `RuntimeImage`. Đã có adapter và evaluator dev để ghép với B. Các benchmark G3.4–G3.7 và việc freeze toàn pipeline chờ detector B và lần chạy tích hợp. Chưa sử dụng bộ test riêng của A/D.
