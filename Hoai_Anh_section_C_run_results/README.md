# Bàn giao phần C – Hoài Anh

## Kết quả dùng để tổng hợp

Trên Kaggle dataset minh3m25/alpr-train-dev-v1 Version 1, CRNN grayscale đọc đúng **438/500 biển (87,6%)** với **94 lỗi chỉnh sửa trên 3.500 ký tự (CER 2,69%)**. Đã nạp lại checkpoint từ gói này và tái hiện dự đoán của cả 500 crop dev. Số liệu đánh giá OCR trên biển cắt theo bounding box chuẩn (GT).

| Lần chạy | Train/dev | Epoch đã chạy | Epoch được chọn | Đúng trọn biển | CER |
|---|---:|---:|---:|---:|---:|
| Pilot | 1.000/200 | 2 | 1 | 0/200 | 100% |
| Grayscale | 5.000/500 | 22 | 17 | 438/500 | 2,69% |
| CLAHE | 5.000/500 | 40 | 40 | 260/500 | 10,69% |

**G3.2 và G3.3 đạt** so với ngưỡng CER ≤20% và exact accuracy ≥55%. Chọn grayscale theo micro-CER trên dev. Cấu hình gồm CNN + BiLSTM hai tầng + CTC, greedy decoding, Adam, batch 64, seed 42 và patience 5. Batch normalization dùng khi train được gộp vào trọng số convolution lúc xuất checkpoint.

**Tích hợp với B/D:** Đã có hàm recognize(), predict() và evaluator dev. Để đo G3.4–G3.6, cần detector đã nạp checkpoint của B, sau đó chạy trên ảnh dev gốc. G3.7 và việc khóa phiên bản toàn pipeline chờ kiểm tra tích hợp. Bộ test riêng do A/D giữ.

## Các file cần dùng

- **runs/grayscale/best.pt** là checkpoint OCR được chọn. SHA256 là ff1d38e0040d23aec53a2f952d8ea12b7ecdb7ccfe9787296ea927ddac4c84be.
- **metrics.csv** tổng hợp các lần chạy của Hoài Anh trong phiên 20261212-230904. Mỗi thư mục trong **runs/** có checkpoint, checksum, config, log từng epoch và dự đoán của checkpoint tốt nhất.
- **runs/grayscale/dev-predictions.csv**, **smoke20.json** và **model-manifest.json** (cùng thư mục) chứa chi tiết 500 dự đoán, 20 mẫu và thông tin môi trường. Ba file bổ sung này được lấy từ lần chạy có cùng SHA256 checkpoint. Đã đối chiếu lại toàn bộ dự đoán với phiên bàn giao.
- **src/** chứa mã train, inference, pipeline và evaluator. **tests/** chứa kiểm thử phần C. **notebooks/C_train_ocr.ipynb** là notebook train trên Kaggle. **manifests/** chứa charset và thông tin split để đối chiếu dữ liệu.
- **docs/plan/** chứa kế hoạch tuần 3 và hợp đồng dữ liệu. Gốc mã là commit b128c02228c713668158f56e6c55d00d5de7c36c của repo nhóm, cùng các file triển khai C trong gói này. **SHA256SUMS.txt** ghi hash của từng file bàn giao.

## Chạy từ thư mục bàn giao trên Windows

Mở PowerShell ngay trong thư mục chứa README này. Trên máy mới, chuẩn bị Python 3.12 và PyTorch phù hợp với GPU. Môi trường đã chạy là Python 3.12.6, torch 2.7.1+cu118, CUDA 11.8, NumPy 2.3.4, Pillow 12.3.0, OpenCV 4.12.0. Đặt biến bundle trỏ tới thư mục đã giải nén của dataset Version 1, nơi có charset.json và annotations/. Dữ liệu ảnh tải theo quyền truy cập của nhóm tại [Kaggle](https://www.kaggle.com/datasets/minh3m25/alpr-train-dev-v1).

~~~powershell
$env:PYTHONPATH = "$PWD\src"
$bundle = '../kaggle-cache/datasets/minh3m25/alpr-train-dev-v1/versions/1'
python verify_dev.py "$bundle"
~~~

Để train lại và lưu vào một thư mục mới:

~~~powershell
$out = Join-Path '..' ("rerun_C_" + (Get-Date -Format 'yyyyMMdd-HHmmss'))
python -m alpr.recognition.train "$bundle" "$out/pilot" --pilot
python -m alpr.recognition.train "$bundle" "$out/grayscale" --ctc-init --batch-norm
python -m alpr.recognition.train "$bundle" "$out/clahe" --variant clahe --ctc-init --batch-norm
~~~

Trên Kaggle, import notebook trong **notebooks/**, bật GPU và gắn Input dataset Version 1. Để chạy các test phần C trên máy đã cài pytest, dùng lệnh dưới đây sau khi đặt PYTHONPATH.

~~~powershell
python -m pytest -q tests/test_c_recognition.py
~~~

Sau khi B giao detector, thêm module của B vào đường dẫn import. Thay detector_b:load_detector trong ví dụ bằng module và hàm thực tế trả về detector đã cấu hình, chạy:

~~~powershell
python -m alpr.pipeline.evaluate_dev "$bundle" runs/grayscale detector_b:load_detector ../section_C_pipeline_dev
~~~
