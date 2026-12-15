# B → C: biên bản bàn giao detector (tuần 2)

- Tuần / gate / người giao / người nhận: Tuần 2 / G2 / B (Khôi) / C (Hoài Anh)
- Dữ liệu: `alpr-train-dev-v1` Version 1 (`alpr-data-v1`, split manifest SHA256 `64144acf…5d1d91b`); không dùng test.
- Nhánh code: `feat/b-detector`. Mọi số liệu dưới đây là **dev (500 ảnh)**; **chưa chạm test**.
- Tình trạng: các số đo dev đã có evidence. G2.1 chưa kiểm đủ theo định nghĩa gate (xem mục Gate). Chưa có số liệu test.

## Inventory và khả năng dùng lại

| Artifact | Đường dẫn | SHA256 / kích thước | Loại | Có trong Git |
| --- | --- | --- | --- | --- |
| Detector checkpoint (YOLOv8n, 1 lớp `plate`) | `artifacts/detector/best.pt` (cục bộ), bản gốc `/kaggle/working/runs/b-detector/weights/best.pt` | `e8f5d425cf2daafbe6c8baac7fbd0e94ada8cba030e224c9ad26b0b5b4eb9a2a` / 5.600.566 byte | runtime | Không (artifacts bị Git bỏ qua) |
| Model manifest | `reports/w2-detector/detector-model-manifest.json` | — | manifest | Có |
| Metric dev | `reports/w2-detector/dev-detection-metrics.json` | — | evaluator | Có |
| Kết quả từng ảnh (top-1) | `reports/w2-detector/dev-per-image.csv` | — | evaluator | Có |
| Tóm tắt predicted crops | `reports/w2-detector/predicted-dev-crops-summary.json` | — | evaluator | Có |
| Mọi detection dev (score ≥ 0,001) | `dev-detections.jsonl` trong `b-detector-w2.zip` | — | evaluator | Không |
| Predicted dev crops (500 PNG) + `predicted-dev-crops.jsonl` | `predicted-dev-crops/` trong `b-detector-w2.zip` | zip 24.139.830 byte | evaluator/train | Không |
| Adapter `detect()` | `src/alpr/detection/detector.py` | — | runtime | Có |
| Evaluator detection | `src/alpr/evaluation/detection.py`, test `tests/test_detection_eval.py` | — | evaluator | Có |
| Script train/evaluate/export | `scripts/b_detector.py` | — | công cụ | Có |

`best.pt` và gói crops không nằm trong Git (quy định dự án). **B gửi `b-detector-w2.zip` cho C qua kênh nhóm / Kaggle**; C kiểm hash `best.pt` sau khi nhận.

## Gate và kết quả thật (dev, N = 500)

| Benchmark | Số đo | Ngưỡng (đề xuất, chưa freeze) | Kết quả |
| --- | --- | --- | --- |
| G2.2 Precision@0,50 (conf 0,25) | 500/501 = 0,9980 (TP 500, FP 1) | ≥ 0,8 | đạt ngưỡng |
| G2.3 Recall@0,50 | 500/500 = 1,0 (FN 0) | ≥ 0,85 | đạt ngưỡng |
| G2.4 mAP50 | 1,0 | ≥ 0,8 | đạt ngưỡng |
| G2.5 mAP50-95 | 0,7614 | ≥ 0,5 | đạt ngưỡng |
| G2.6 Predicted crops hợp lệ | 500/500, coverage 1,0, không lỗi crop, không ảnh miss | = 1 | đạt |
| G2.1 Detector nạp lại | Chưa kiểm đủ: chưa chạy 20 ảnh + kiểm manifest/offline reload theo định nghĩa gate | = 1 | **CHƯA ĐO** |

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

Môi trường: Kaggle, Python 3.13.16, torch 2.11.0+cu130, ultralytics 8.3.0, 1× Tesla T4 (15 GB). Chưa khóa lockfile; khác với đề xuất ban đầu torch 2.5.1.
Train: YOLOv8n khởi tạo từ `yolov8n.pt` (COCO, tải từ release Ultralytics 8.3.0; chưa ghi giấy phép riêng), imgsz 640, batch 16, seed 42, deterministic, tắt flip, patience 5, 30 epoch, toàn bộ 5.000 ảnh train; thời gian train 0,521 giờ.

```text
python -X utf8 scripts/b_detector.py make-yaml --bundle auto --out /kaggle/working/data.yaml
python -X utf8 scripts/b_detector.py train --data /kaggle/working/data.yaml --epochs 30 --project /kaggle/working/runs --name b-detector
python -X utf8 scripts/b_detector.py evaluate --bundle <bundle> --checkpoint <best.pt> --out /kaggle/working/out
python -X utf8 scripts/b_detector.py export-crops --bundle <bundle> --checkpoint <best.pt> --out /kaggle/working/out
python -X utf8 scripts/b_detector.py manifest --checkpoint <best.pt> --bundle <bundle> --data-manifest manifests/data-v1/data-manifest.json --out-dir /kaggle/working/out
```

`evaluate`/`export-crops` đọc SHA256 mong đợi từ `configs/detector-v1.json` (đổi bằng `--expected-sha256`), từ chối bundle thiếu/thừa ID dev so với split manifest Version 1. `manifest` xác minh hash checkpoint và split manifest, copy `best.pt` + config vào `--out-dir`, rồi ghi `detector-model-manifest.json` đã validate theo `ModelManifest`.

Trên Kaggle phải tắt các tích hợp ngoài của Ultralytics (wandb, raytune…) nếu không train lỗi; bản `scripts/b_detector.py` mới tự tắt.
Pilot trước đó (3 epoch, 20% train) chỉ để kiểm tốc độ/lỗi, không dùng để báo cáo.

## Hạn chế và lưu ý

- Dev được dùng để chọn epoch (`best.pt` theo mAP50-95) → số dev hơi lạc quan; số cuối cùng phải lấy trên test sau freeze (D).
- CCPD Base khá dễ và mỗi ảnh chỉ có một biển số; recall 1,0 trên dev không bảo đảm cho dữ liệu khó (Blur/Tilt/Challenge…), chưa đo.
- 1 FP là ở protocol P/R nhiều bbox (có ảnh có thêm bbox thứ hai ≥ 0,25); pipeline chỉ dùng top-1 nên không ảnh hưởng crops.
  Chưa phân tích ảnh nào (per-image CSV chỉ lưu top-1).
- Chưa làm: kiểm nạp lại offline đủ 20 ảnh (G2.1), lockfile môi trường, ghi giấy phép/URL checkpoint khởi tạo, phân tích lỗi chi tiết, `RunManifest` đầy đủ hash (data/split/config).
- `detector-model-manifest.json` trong Git sẽ được thay bằng bản tạo trên Kaggle (ultralytics 8.3.0) cùng gói ZIP mới; bản manifest cũ không hợp lệ theo `ModelManifest`.
- Test chưa được mở; không export crop test.

## Checklist người nhận

[ ] verify hash `best.pt` = `e8f5d425…eb9a2a` [ ] chạy `detect()` trên một batch dev, đúng bbox gốc [ ] đọc `predicted-dev-crops.jsonl`, crop ID khớp ảnh cha
[ ] GT isolation (runtime không đọc nhãn) [ ] ký nhận hoặc từ chối: ………
