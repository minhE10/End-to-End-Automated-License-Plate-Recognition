# Bàn giao C → D · Pipeline đọc biển số

**Người nhận: Kiên (D).** Pipeline đọc đúng **441/500 biển (88,2%)** trên ảnh dev gốc, với **84 lỗi chỉnh sửa/3.500 ký tự (CER 2,40%)**. Kiên có thể bắt đầu bằng lệnh `reload20` bên dưới để xác nhận cài đặt trước khi phối hợp với lead mở test.

## Bản bàn giao và dữ liệu

| Đầu vào | Phiên bản / vị trí | SHA256 |
|---|---|---|
| Detector YOLOv8n | [ZIP của Khôi](https://drive.google.com/file/d/12QE7ETnxgshKPYAl1pMQXOWmTwziXzjt/view?usp=drive_link), lấy `best.pt` sau khi giải nén | ZIP `03a4713d3e7f70bb2af21f174a1929c9f06d0165b7410f96f208de7b69a32264`; checkpoint `e8f5d425cf2daafbe6c8baac7fbd0e94ada8cba030e224c9ad26b0b5b4eb9a2a` |
| OCR CRNN grayscale | [Checkpoint epoch 17 tại commit bàn giao OCR](https://github.com/minhE10/End-to-End-Automated-License-Plate-Recognition/blob/281f0afc2eefb99d13a0b24c7f991a22f652a4f9/Hoai_Anh_section_C_run_results/runs/grayscale/best.pt), dùng **Download raw file** | `ff1d38e0040d23aec53a2f952d8ea12b7ecdb7ccfe9787296ea927ddac4c84be` |
| Dataset dev | [minh3m25/alpr-train-dev-v1, Version 1](https://www.kaggle.com/datasets/minh3m25/alpr-train-dev-v1/versions/1), chọn thư mục có `split-manifest.json` và `annotations/` | Split manifest `64144acff07c9a4bd55fb54d4bb6542258314416b4e9789897a09c5ba5d1d91b` |

Mã thực thi ở commit `9b91760834b65cb83296ed36de8261e11369d75c`. Adapter detector giống từng byte với `fd6cb95` và `652ba7f` của B. Trọng số được kiểm hash trước khi nạp. Dùng cây thư mục của nhánh PR để có cả code, môi trường và dự đoán tham chiếu.

## Chạy trên Windows, Python 3.12

Từ gốc repo sau khi checkout nhánh `feat/c-ocr-pipeline`, tạo venv CPU và cài các phiên bản đã thử trong môi trường sạch. Đặt hai checkpoint ở hai thư mục riêng. Thay ba đường dẫn ví dụ bằng vị trí thực tế trên máy của Kiên.

~~~powershell
py -3.12 -m venv .venv-c
$py = '.\.venv-c\Scripts\python.exe'
& $py -m pip install -r requirements-c-windows-cpu.txt
$bundle = 'D:/ALPR/train-dev-v1'
$det = 'D:/ALPR/b-detector-w2/best.pt'
$ocr = 'D:/ALPR/ocr-grayscale/best.pt'
Get-FileHash -Algorithm SHA256 -LiteralPath $det,$ocr
& $py scripts/run_c_pipeline.py reload20 --bundle $bundle --detector $det --ocr $ocr --device cpu --output ../verify-D-20
& $py scripts/run_c_pipeline.py dev --bundle $bundle --detector $det --ocr $ocr --device cpu --output ../verify-D-dev
~~~

Mỗi lệnh cần một thư mục output mới. `reload20` đối chiếu 20 ảnh dev đầu tiên với dự đoán tham chiếu, yêu cầu status và chuỗi trùng khớp, sai lệch tối đa mỗi tọa độ bbox ≤0,1 pixel. Lệnh bật chặn mạng tại tầng Python trước khi import model. Kiên lưu `metrics.json` và phản hồi commit, môi trường, số ảnh khớp hoặc traceback ở [issue #7](https://github.com/minhE10/End-to-End-Automated-License-Plate-Recognition/issues/7).

Để gọi trên một ảnh RGB uint8, đặt `PYTHONPATH=src` trong môi trường của ứng dụng rồi dùng:

~~~python
from pathlib import Path
from alpr.interfaces import RuntimeImage
from alpr.pipeline.runtime import load_pipeline

pipeline = load_pipeline(Path(detector_checkpoint), Path(ocr_checkpoint), device="cpu")
prediction = pipeline.predict(RuntimeImage("image-001", rgb_pixels))
~~~

## Kết quả và giới hạn

| Chế độ dev | Đúng trọn biển | Lỗi chỉnh sửa | CER |
|---|---:|---:|---:|
| OCR trên GT crop, grayscale | 438/500 (87,6%) | 94/3.500 | 2,69% |
| OCR trên GT crop, CLAHE | 260/500 (52,0%) | 374/3.500 | 10,69% |
| OCR trên crop dự đoán top-1, IoU ≥ 0,50 và crop hợp lệ | 441/500 (88,2%) | 84/3.500 | 2,40% |
| Pipeline trên toàn bộ ảnh gốc | 441/500 (88,2%) | 84/3.500 | 2,40% |

Nselected = Ncrop_valid = Nmatched = 500, unmatched = 0. Đã kiểm đúng 500 ID và validate 500 bản ghi pipeline theo schema. Ngưỡng runtime 0,25; NMS IoU 0,50; top-1 theo score, hòa thì chọn theo bbox. E2E exact so khớp toàn chuỗi trên mọi ảnh. Có 59 biển sai dù pipeline trả trạng thái ok. Ví dụ, một biển bị bỏ ký tự cuối lặp và một biển nhận sai ký tự tỉnh dù IoU của cả hai đều trên 0,90. Xem ID, GT và chuỗi dự đoán trong [coverage.json](../reports/w3-pipeline/coverage.json).

- **G3.1–G3.3:** có test shape/CTC/backward và bằng chứng OCR trên GT đạt hai ngưỡng chất lượng.
- **G3.4–G3.6:** đạt ngưỡng CER/exact trên predicted crop và exact toàn dev. [Metrics](../reports/w3-pipeline/metrics.json) · [Dự đoán 500 ảnh](../reports/w3-pipeline/predictions.json).
- **G3.7:** có bằng chứng chạy pixel-only, coverage, hash và nạp lại. GPU local tái hiện 20/20; Windows CPU trong venv cài mới cũng tái hiện 20/20 theo tiêu chí trên. Chờ lead review và Kiên xác nhận sử dụng trên máy D. [GPU](../reports/w3-pipeline/reload20.json) · [CPU sạch](../reports/w3-pipeline/clean-cpu-reload20.json).
- **Test cuối/G4:** thuộc D. C chỉ dùng train/dev. Nếu detector, OCR, threshold hoặc split thay đổi, cần đo lại dev và ghi phiên bản mới trước khi dùng test.

## Bằng chứng cùng phiên bản

[Run manifest](../reports/w3-pipeline/run-manifest.json) khóa mã chạy, config, môi trường GPU, hash và số liệu. [Release candidate](../reports/w3-pipeline/release-candidate.json) liệt kê checkpoint và bằng chứng để Kiên kiểm tra, chờ lead quyết định trạng thái release. Cả hai manifest đã validate với schema của repo. Môi trường CPU độc lập dùng `requirements-c-windows-cpu.txt`. Bộ test repo tại lần bàn giao đạt **75 passed**. CLI của PR tái hiện 500/500 bản ghi của lần chạy gốc về detection, OCR, trạng thái và nhãn đối chiếu; mỗi lần chạy ghi run ID và thời gian đo riêng.
