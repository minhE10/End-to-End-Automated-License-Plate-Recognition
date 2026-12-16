# Train OCR cho phần C

Từ thư mục gốc repository, dùng Python 3.11 trở lên với PyTorch, NumPy, Pillow và OpenCV (cho CLAHE). Script tự chọn CUDA khi PyTorch nhận được GPU. Cần khoảng 120 MB RAM riêng cho tensor ảnh train/dev, ngoài bộ nhớ framework và DataLoader.

## Local (PowerShell)

Dataset đã tải nằm ở đường dẫn dưới đây. Mỗi lệnh dùng một thư mục kết quả mới để giữ riêng các lần chạy.

```powershell
$env:PYTHONPATH = 'src'
$bundle = '../kaggle-cache/datasets/minh3m25/alpr-train-dev-v1/versions/1'
python -m alpr.recognition.train $bundle ../runs/pilot --pilot
python -m alpr.recognition.train $bundle ../runs/grayscale --ctc-init --batch-norm
python -m alpr.recognition.train $bundle ../runs/clahe --variant clahe --ctc-init --batch-norm
```

Nếu chạy trên máy khác, cài các thư viện vào môi trường Python của dự án. Chọn bản PyTorch hỗ trợ GPU của máy. Để tải dữ liệu bằng tài khoản Kaggle có quyền truy cập, chạy từ gốc repo như sau.

```powershell
python -m pip install kagglehub
$env:KAGGLEHUB_CACHE = (Resolve-Path ..).Path + '/kaggle-cache'
python -c "import kagglehub; print(kagglehub.dataset_download('minh3m25/alpr-train-dev-v1/versions/1'))"
```

## Kaggle

Import [C_train_ocr.ipynb](../../../notebooks/C_train_ocr.ipynb), bật GPU rồi gắn dataset `minh3m25/alpr-train-dev-v1` Version 1 qua Add Input. Chạy Run All và lưu phiên bản kèm output. Notebook chứa mã train và dùng bộ tiền xử lý từ dataset.

## Kết quả và suy luận

Pilot dùng 1.000/200 crop và 2 epoch. Run đầy đủ dùng 5.000/500 crop GT, Adam 0,001, tối đa 40 epoch và dừng sau 5 epoch liên tiếp không cải thiện dev micro-CER. Cờ `--ctc-init` khởi tạo các lớp convolution theo He và bias của CTC blank bằng 5. Bỏ cờ để tái lập baseline mặc định của PyTorch. Chọn checkpoint có dev CER thấp nhất. Mỗi run lưu `best.pt`, `best.sha256`, `best-dev.json`, `history.jsonl` và `config.json`.

```python
from pathlib import Path
from alpr.interfaces import RuntimeCrop
from alpr.recognition.inference import PlateRecognizer

run = Path("../runs/grayscale")
ocr = PlateRecognizer(run / "best.pt", (run / "best.sha256").read_text().strip())
result = ocr.recognize([RuntimeCrop("crop-1", "image-1", rgb_crop)])
```

`rgb_crop` là mảng NumPy RGB uint8. Khi B giao detector, ghép bằng `PlatePipeline(detector, ocr, run_id)` trong `alpr.pipeline.predict`. Để đánh giá 500 ảnh dev, cấp một hàm Python không tham số trả về detector đã nạp checkpoint B, rồi truyền tên module và tên hàm vào CLI. Ví dụ với hàm `load_detector` trong module `detector_b` do bên tích hợp cung cấp:

```powershell
python -m alpr.pipeline.evaluate_dev $bundle ../runs/grayscale detector_b:load_detector ../runs/pipeline-dev
```

Kết quả gồm metric trên cả split, metric OCR trên các crop dự đoán có IoU ≥ 0,50 và dự đoán từng ảnh, kể cả ảnh không phát hiện được biển.

