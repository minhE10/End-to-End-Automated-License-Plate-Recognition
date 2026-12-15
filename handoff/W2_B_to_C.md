# B → C: biên bản bàn giao detector (tuần 2)

- Tuần / gate / người giao / người nhận: Tuần 2 / G2 / B (Khôi) / C (Hoài Anh)
- Dữ liệu: `alpr-train-dev-v1` Version 1 (`alpr-data-v1`, split manifest SHA256 `64144acf…5d1d91b`); không dùng test.
- Nhánh code: `feat/b-detector`. Mọi số liệu dưới đây là **dev (500 ảnh)**; **chưa chạm test**.
- Tình trạng: các số đo dev (G2.2–G2.6) và G2.1 đều có evidence thật (xem mục Gate). Chưa có số liệu test.
- Gói bàn giao: `b-detector-w2.zip`, **24.161.392 byte, SHA256 `03a4713d3e7f70bb2af21f174a1929c9f06d0165b7410f96f208de7b69a32264`**. Link tải (Google Drive, ai có link đều xem được): https://drive.google.com/file/d/12QE7ETnxgshKPYAl1pMQXOWmTwziXzjt/view?usp=drive_link — sau khi tải, C kiểm `Get-FileHash <file> -Algorithm SHA256` (Windows) hoặc `sha256sum <file>` (Linux) phải đúng giá trị này. (bản này thay hoàn toàn bản ZIP cũ 24.139.830 byte đã gửi ngày 13/12; bản cũ có crop JSONL sai contract và manifest sai schema, **không dùng nữa**).

## Inventory và khả năng dùng lại

| Artifact | Đường dẫn | SHA256 / kích thước | Loại | Có trong Git |
| --- | --- | --- | --- | --- |
| Detector checkpoint (YOLOv8n, 1 lớp `plate`) | `artifacts/detector/best.pt` (cục bộ), bản gốc `/kaggle/working/runs/b-detector/weights/best.pt` | `e8f5d425cf2daafbe6c8baac7fbd0e94ada8cba030e224c9ad26b0b5b4eb9a2a` / 5.600.566 byte | runtime | Không (artifacts bị Git bỏ qua) |
| Model manifest (`ModelManifest`, READY, đã validate) | `reports/w2-detector/detector-model-manifest.json` | tạo trên Kaggle, ultralytics 8.3.0, `data_manifest_sha256 25259a91…c640b2`, `split_manifest_sha256 64144acf…5d1d91b`, `config_sha256 f3c888ea…da49c` | manifest | Có |
| Config runtime/train | `configs/detector-v1.json` (bản copy `reports/w2-detector/detector-v1.json`) | `f3c888eae163fcd24276cd242c17b2b2cbe75b397fa9745fec04a2b0159da49c` / 860 byte | runtime | Có |
| Metric dev | `reports/w2-detector/dev-detection-metrics.json` | `3d78f84b0b8645da1818ac2aa4d5407bfabf575d1ca54ff19af111faa934cefe` | evaluator | Có |
| Kết quả từng ảnh (top-1) | `reports/w2-detector/dev-per-image.csv` | `0bdb259faab7330966655b0c1ab65a1b6a052148712c97c7bd0f35d9602a70da` | evaluator | Có |
| Tóm tắt predicted crops | `reports/w2-detector/predicted-dev-crops-summary.json` | `06c07e35646f22317945f4d921ae57eeeb0ca283a36f1cba61c6fb3f2f6a87ff` | evaluator | Có |
| Bằng chứng G2.1 (venv sạch, ≥ 20 ảnh) | `reports/w2-detector/g21-reload-log.json`, `g21-reload-console.txt` | — | kiểm gate | Có |
| Danh sách gói cài được cho detector | `requirements-detector.txt` (ultralytics==8.3.0, numpy<2, Pillow<13 qua `requirements-data.txt`) | — | môi trường | Có |
| Khóa môi trường đã kiểm trên venv sạch (65 gói, không có đường dẫn cục bộ) | `reports/w2-detector/clean-env-freeze.txt` | — | môi trường | Có |
| Kết quả pytest trong venv sạch (33 passed) | `reports/w2-detector/clean-env-pytest-console.txt` | — | kiểm môi trường | Có |
| Mọi detection dev (score ≥ 0,001) | `dev-detections.jsonl` trong `b-detector-w2.zip` | `3cb335f09c4ecf345af581c5c65df3cb6b9bfad7577652d7f4fd806e60a54fd8` / 178.290 byte | evaluator | Không |
| Predicted dev crops (500 PNG) | `predicted-dev-crops/` trong `b-detector-w2.zip` | — | evaluator/train | Không |
| `predicted-dev-crops.jsonl` (chuẩn `OCRCrop`, không có `score`) | trong `b-detector-w2.zip` | `c7facfec84d960b1b8dccc9acced2d99fb1613aed506733073f8a366bfec15a3` / 356.839 byte | evaluator | Không |
| `predicted-dev-top1-detections.jsonl` (`DetectionPrediction`, có `score`) | trong `b-detector-w2.zip` | `6ca8d9ed50f598ca651149ef1a91d03ccd0feadfdfc0a2b8c5e8ddfee5a59e7a` / 172.781 byte | evaluator | Không |
| Gói bàn giao | `b-detector-w2.zip` (chứa `best.pt`, manifest, config, evidence, crops, log G2.1 bản đầu, `pip-freeze.txt`) | `03a4713d3e7f70bb2af21f174a1929c9f06d0165b7410f96f208de7b69a32264` / 24.161.392 byte | gói | Không |

Trong ZIP, `pip-freeze.txt` là toàn bộ image Kaggle (có `google-colab @ file:///colabtools/…`, `Pillow==13.0.0`), **không cài được và không dùng**; `g21-reload-log.json`/`g21-reload-console.txt` trong ZIP là bản đầu. Bản có hiệu lực là các file trong Git ở `reports/w2-detector/` (bảng trên). Checkpoint, manifest, crops và metrics trong ZIP không đổi.
| Adapter `detect()` | `src/alpr/detection/detector.py` | — | runtime | Có |
| Evaluator detection | `src/alpr/evaluation/detection.py`, test `tests/test_detection_eval.py` | — | evaluator | Có |
| Script train/evaluate/export/manifest | `scripts/b_detector.py` | — | công cụ | Có |
| Script kiểm G2.1 (nạp lại offline, 20 ảnh) | `scripts/g21_reload_check.py` | — | công cụ | Có |

`best.pt` và gói crops không nằm trong Git (quy định dự án). B bàn giao `b-detector-w2.zip` qua link Drive ở đầu file; C kiểm SHA256 của ZIP rồi kiểm hash `best.pt` bên trong sau khi giải nén.

## Gate và kết quả thật (dev, N = 500)

| Benchmark | Số đo | Ngưỡng (đề xuất, chưa freeze) | Kết quả |
| --- | --- | --- | --- |
| G2.2 Precision@0,50 (conf 0,25) | 500/501 = 0,9980 (TP 500, FP 1) | ≥ 0,8 | đạt ngưỡng |
| G2.3 Recall@0,50 | 500/500 = 1,0 (FN 0) | ≥ 0,85 | đạt ngưỡng |
| G2.4 mAP50 | 1,0 | ≥ 0,8 | đạt ngưỡng |
| G2.5 mAP50-95 | 0,7614 | ≥ 0,5 | đạt ngưỡng |
| G2.6 Predicted crops hợp lệ | 500/500, coverage 1,0, không lỗi crop, không ảnh miss | = 1 | đạt |
| G2.1 Detector nạp lại | Tiến trình Python mới trong venv sạch, mạng bị chặn (`network_blocked: true`), kiểm hash/task/1 lớp khi nạp, chạy 20 ảnh dev đầu tiên: **20/20** ảnh cho đúng detection của lần `evaluate` (bbox ≤ 0,5 px, score ≤ 1e-3) | ≥ 20 ảnh đã kiểm và cả 20 khớp | **đạt** (Kaggle 15/12/2026, log `g21-reload-log.json`, `min_images: 20`) |

Lệnh G2.1 (đã chạy thật, log ở `reports/w2-detector/g21-reload-console.txt`): `python -X utf8 scripts/g21_reload_check.py --bundle <bundle> --checkpoint <best.pt> --reference <out>/dev-detections.jsonl --out <out>/g21-reload-log.json`. Script **chỉ báo PASS khi đã kiểm ≥ 20 ảnh** (`--min-images` mặc định 20, không cho đặt dưới 20; `--n` nhỏ hơn mức tối thiểu bị từ chối trước khi chạy). Phạm vi: chặn mạng bằng cách ghi đè socket trong chính tiến trình; Kaggle không cho tách mạng ở mức hệ điều hành (`unshare -rn` thất bại) nên **không phải** môi trường tắt internet thật. Chỉ đọc split dev. Reference là lần `evaluate` chạy trong chính venv sạch đó; so với bản phát hành xem mục "Môi trường cài được".

AP theo ngưỡng IoU: 0,5–0,65 → 1,0; 0,70 → 0,990; 0,75 → 0,968; 0,80 → 0,862; 0,85 → 0,583; 0,90 → 0,206; 0,95 → 0,005.
Evaluator: `alpr-det-eval-v1` (101 điểm nội suy kiểu COCO, mỗi ảnh một GT, tối đa 100 detection/ảnh, score ≥ 0,001).
Số Ultralytics tự báo trong log train (mAP50-95 ≈ 0,789) dùng cách nội suy khác; **báo cáo dùng số của evaluator (0,7614)**.

## Cách dùng detector (cho C)

- Policy runtime: `detect()` trả mọi candidate sau NMS IoU 0,50, score ≥ 0,001, bbox pixel ảnh gốc (đã undo letterbox, đã clip), sắp theo score giảm, hòa thì theo bbox.
  `select_top1(dets, conf=0.25)` chọn một bbox; không có bbox ≥ 0,25 → `no_detection`/`low_confidence` do orchestrator quyết định.
- Predicted crops: top-1, conf ≥ 0,25, crop chữ nhật padding 0, lưu PNG RGB. Mỗi dòng `predicted-dev-crops.jsonl` theo đúng `OCRCrop` của data-contract (**không có `score`**): `crop_id` (`<sample_id>:pred0`), `sample_id`, `bbox_xyxy`, `sha256`, `parent_image_sha256`, `detector_checkpoint_sha256`, `plate_text_nfc = null`, `crop_kind = pred_bbox`. Không nhầm với GT crops (`gt_bbox`).
  `score` nằm ở `predicted-dev-top1-detections.jsonl` (bản ghi `DetectionPrediction`, `detection_id` = `<sample_id>:d0`, tương ứng crop có cùng `sample_id`).
- Đầu vào `RuntimeImage.pixels` là uint8 RGB; adapter tự đổi sang BGR đúng một lần cho Ultralytics.

```python
from alpr.detection.detector import YoloDetector, select_top1
from alpr.interfaces import RuntimeImage
# SHA256 mong đợi nằm trong configs/detector-v1.json (detector_checkpoint_sha256);
# hash được kiểm TRƯỚC khi nạp, và checkpoint phải là task=detect, đúng một lớp {0: "plate"}.
EXPECTED = "e8f5d425cf2daafbe6c8baac7fbd0e94ada8cba030e224c9ad26b0b5b4eb9a2a"
det = YoloDetector("artifacts/detector/best.pt", expected_sha256=EXPECTED)   # cần ultralytics==8.3.0
# sai hash / sai task / nhiều lớp / thiếu file -> CheckpointError, không trả kết quả sai âm thầm
dets = det.detect(RuntimeImage(sample_id, pixels_uint8_rgb))
top = select_top1(dets, 0.25)
```

## Tái lập (đã chạy thật trên Kaggle)

Môi trường train/evaluate bản phát hành: Kaggle (image sẵn có), Python 3.13.16, torch 2.11.0+cu130, torchvision 0.26.0+cu130, ultralytics 8.3.0, numpy 1.26.4, opencv-python 4.11.0.86, pillow 13.0.0, jsonschema 4.26.0, PyYAML 6.0.3, Tesla T4. Khác với đề xuất ban đầu torch 2.5.1. Danh sách gói của image Kaggle đó không cài lại được; dùng mục "Môi trường cài được" bên dưới.

## Môi trường cài được (cho C)

```text
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux: source .venv/bin/activate
pip install -r requirements-detector.txt
pip install pytest
python -m pytest tests/test_detection_eval.py tests/test_detection_contract.py -q   # 33 passed
```

`requirements-detector.txt` ghim `ultralytics==8.3.0`, `numpy>=1.26,<2` và kế thừa `requirements-data.txt` (`Pillow>=10.4,<13`, `jsonschema`). `torch` không bị ghim: ultralytics tự kéo bản mới nhất tương thích.

Đã chạy thật trên venv trống (Kaggle 15/12/2026, Python 3.13.16, tạo bằng `uv venv`): torch 2.15.0+cu132, ultralytics 8.3.0, numpy 1.26.4, **Pillow 12.3.0**, CUDA True; khóa môi trường 65 gói ở `reports/w2-detector/clean-env-freeze.txt`. Kết quả trong venv này: pytest **33 passed**; `evaluate` cho precision 0,9980, recall 1,0, mAP50 1,0, mAP50-95 0,7614 và `dev-detection-metrics.json`, `predicted-dev-crops-summary.json` **trùng hash** với bản phát hành; G2.1 PASS 20/20.
Các file `dev-detections.jsonl`, `dev-per-image.csv`, `predicted-dev-crops.jsonl`, `predicted-dev-top1-detections.jsonl` chạy lại trong venv này **không trùng hash** với bản trong ZIP vì torch đổi từ 2.11 lên 2.15; đã so từng giá trị: số dòng, ID, thứ tự, cấu trúc giống hệt, **lệch toạ độ/score tối đa 0,000122** (nhiễu số thực 32 bit, nhỏ hơn ngưỡng G2.1 0,5 px khoảng 4000 lần), không ảnh nào đổi top-1. Vì vậy hash trong manifest vẫn là hash của bản trong ZIP; C dùng ZIP, không cần sinh lại.
`pip install ultralytics==8.3.0` hạ numpy xuống 1.26.4 và in nhiều dòng đỏ "dependency conflicts" với các gói có sẵn của Kaggle (shap, jax…); các gói đó dự án không dùng, kết quả không bị ảnh hưởng.
Train: YOLOv8n khởi tạo từ `yolov8n.pt` (COCO, tải từ release Ultralytics 8.3.0; chưa ghi giấy phép riêng), imgsz 640, batch 16, seed 42, deterministic, tắt flip, patience 5, 30 epoch, toàn bộ 5.000 ảnh train; thời gian train 0,521 giờ.

```text
python -X utf8 scripts/b_detector.py make-yaml --bundle auto --out /kaggle/working/data.yaml
python -X utf8 scripts/b_detector.py train --data /kaggle/working/data.yaml --epochs 30 --project /kaggle/working/runs --name b-detector
python -X utf8 scripts/b_detector.py evaluate --bundle <bundle> --checkpoint <best.pt> --out /kaggle/working/out
python -X utf8 scripts/b_detector.py export-crops --bundle <bundle> --checkpoint <best.pt> --out /kaggle/working/out
python -X utf8 scripts/b_detector.py manifest --checkpoint <best.pt> --bundle <bundle> --data-manifest manifests/data-v1/data-manifest.json --out-dir /kaggle/working/out
```

`evaluate`/`export-crops` đọc SHA256 mong đợi từ `configs/detector-v1.json` (`detector_checkpoint_sha256`). `--expected-sha256` chỉ là xác nhận tuỳ chọn: **giá trị phải bằng hash trong config, khác thì lệnh dừng** (muốn đổi checkpoint phải sửa config và phát hành lại, không ghi đè bằng tham số). Cả ba lệnh từ chối bundle thiếu/thừa ID dev so với split manifest Version 1. `manifest` xác minh hash checkpoint và split manifest, copy `best.pt` + config vào `--out-dir`, rồi ghi `detector-model-manifest.json` đã validate theo `ModelManifest`.

Trên Kaggle phải tắt các tích hợp ngoài của Ultralytics (wandb, raytune…) nếu không train lỗi; bản `scripts/b_detector.py` mới tự tắt.
Pilot trước đó (3 epoch, 20% train) chỉ để kiểm tốc độ/lỗi, không dùng để báo cáo.

## Hạn chế và lưu ý

- Dev được dùng để chọn epoch (`best.pt` theo mAP50-95) → số dev hơi lạc quan; số cuối cùng phải lấy trên test sau freeze (D).
- CCPD Base khá dễ và mỗi ảnh chỉ có một biển số; recall 1,0 trên dev không bảo đảm cho dữ liệu khó (Blur/Tilt/Challenge…), chưa đo.
- 1 FP là ở protocol P/R nhiều bbox (có ảnh có thêm bbox thứ hai ≥ 0,25); pipeline chỉ dùng top-1 nên không ảnh hưởng crops.
  Chưa phân tích ảnh nào (per-image CSV chỉ lưu top-1).
- Chưa làm: ghi giấy phép/URL chính thức của checkpoint khởi tạo `yolov8n.pt`, phân tích 1 FP cụ thể, đo trên dữ liệu khó (ngoài `ccpd_base`).
- Đã làm lại theo review PR #5: manifest đúng `ModelManifest` (có test), crop JSONL đúng `OCRCrop` (không `score`), từ chối bundle thiếu/thừa ID dev so với split manifest Version 1, loader kiểm SHA256/task/một lớp `plate`, lockfile môi trường, G2.1 có log thật. `pytest tests/test_detection_eval.py tests/test_detection_contract.py`: **33 passed** trên máy cục bộ (Python 3.12.6) và trong venv sạch trên Kaggle (Python 3.13.16).
- Đã làm lại theo review lần 2 của PR #5: G2.1 chỉ PASS khi kiểm đủ ≥ 20 ảnh (có test hồi quy cho `--n 0`, `--n 19`, `--min-images 5`), `manifest`/`evaluate`/`export-crops` từ chối `--expected-sha256` khác hash trong config (có test hồi quy), thêm `requirements-detector.txt` và kiểm trên venv sạch.
- Lưu ý `pip freeze` ghi `ultralytics==8.3.0`; `framework_version` trong manifest cũng là `8.3.0` (manifest tạm tạo trên máy cục bộ có 8.3.209 đã bị thay).
- Test chưa được mở; không export crop test.

## Checklist người nhận

[ ] verify hash `best.pt` = `e8f5d425…eb9a2a` [ ] chạy `detect()` trên một batch dev, đúng bbox gốc [ ] đọc `predicted-dev-crops.jsonl`, crop ID khớp ảnh cha
[ ] GT isolation (runtime không đọc nhãn) [ ] ký nhận hoặc từ chối: ………
