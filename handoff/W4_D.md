# Bàn giao kỹ thuật D

Phạm vi: D01–D05 và D07; báo cáo đồ án, slide và kịch bản demo để người dùng làm. Các kết quả test đã
được mở trước phiên hoàn thiện này. Không đổi checkpoint, threshold, preprocessing
hay decoder sau khi xem test. Đây là biên bản chạy và hướng dẫn kỹ thuật.

| Hạng mục | Bằng chứng |
| --- | --- |
| Nhận C, kiểm hash và reload offline | `reports/runs/d-reload20/metrics.json`, 20/20 dev |
| Demo ảnh đơn/batch và sáu fixture | `scripts/demo.py`, `tests/test_d_demo.py` |
| Final test | `reports/runs/test-eval-v1/evaluation`, đủ 500 ID |
| Latency CPU | `reports/runs/d-latency/latency.csv`, 20 warmup, 200 dev, batch 1 |
| Strata, per-image và audit 46/46 lỗi | `reports/runs/d-analysis` |
| Ablation đã chọn trên dev | `reports/w3-pipeline/ocr-ablation.csv` |
| Môi trường mới, kiểm thử, G4 | `reports/w4-d/g4-evidence.json` |
| Gói nộp cục bộ | `dist/alpr-d-v1.zip`, kèm SHA256 và manifest |

Test: E2E **454/500 = 90,8%**, Wilson 95% **87,95–93,03%**; CER **82/3.500 = 2,3429%**.
Joint@0,50 **454/500**. Detection P **500/501 = 99,80%**, R **500/500 = 100%**,
AP50 **1,0**, mAP50–95 **0,74060** theo evaluator COCO-style 101 điểm của repo.
OCR GT crop **448/500**, CER **77/3.500**; predicted matched crop **454/500**,
CER **82/3.500**, matched coverage **500/500**. Không bỏ ảnh lỗi khỏi mẫu số.

Latency CPU: pipeline p50 **61,66 ms**, p95 **84,27 ms**; gồm đọc ảnh p50 **67,96 ms**,
p95 **90,82 ms**. RAM RSS quan sát lớn nhất khoảng **410,16 MiB**. Đo trên máy hiện tại,
4 PyTorch threads, filesystem đã ấm; không suy ra tốc độ GPU hoặc máy khác.

46 ảnh sai có 59 phép thay, 16 phép xóa và 7 phép chèn ký tự. Toàn bộ có hình đối chiếu
GT/pred và traceback ký tự. Bins strata là phân tích mô tả sau exposure, không dùng chọn
mô hình. Nhóm rỗng có N=0 và metric=null. Giữ kết quả custom CCPD Base riêng với benchmark
CCPD chính thức; phạm vi biển số Trung Quốc không chứng minh tổng quát sang biển Việt Nam.

## Chạy lại

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pytest -q --basetemp reports/runs/pytest-new
& $py scripts/run_c_pipeline.py reload20 --bundle data/raw/alpr-dev-v1 --detector artifacts/detector/best.pt --ocr artifacts/ocr/best.pt --device cpu --output reports/runs/reload-new
& $py scripts/benchmark_d.py --output reports/runs/latency-new
& $py scripts/analyze_d.py --output reports/runs/analysis-new
& $py scripts/evaluate_test.py --freeze reports/runs/test-eval-v1/pre-evaluation-freeze.json --output reports/runs/test-new
& $py scripts/verify_d_gate.py
& $py scripts/verify_d_release.py dist/alpr-d-v1
```

Nếu chưa có dev bundle, tải Kaggle `minh3m25/alpr-train-dev-v1`, Version 1 vào
`data/raw/alpr-train-dev-v1-kaggle.zip`, rồi chạy `scripts/prepare_dev_data.py`.
Test bundle là `minh3m25/alpr-test`, Version 1; import bằng `scripts/prepare_test_data.py`
và giữ ở khu vực đánh giá. Các lệnh không ghi đè output đã có.

Package runtime chỉ chứa model, code suy luận, config, ba ảnh demo và hướng dẫn;
gold, per-image test và hình audit nằm riêng trong `evaluation`. Không commit dataset,
checkpoint hay ZIP vào Git. Source đang ở nhánh D, có thay đổi chưa commit; inventory
SHA256 ghi chính xác file được đóng gói, không coi HEAD là toàn bộ code mới.

G4 trong evidence là kết quả kiểm tra kỹ thuật tự động theo bảy benchmark đã định;
quyết định nghiệm thu của lead và báo cáo đồ án là công việc riêng.
