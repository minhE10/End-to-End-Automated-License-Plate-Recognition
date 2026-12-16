# End-to-End Automated License Plate Recognition

**Two-Stage Detection & Sequence OCR — kế hoạch `alpr-plan-v1`, ngày 08/11/2026.**

Pipeline MVP: ảnh pixel → **YOLOv8n** phát hiện biển số → crop/preprocess →
**CRNN (CNN + BiLSTM + CTC Loss)** → greedy CTC decoding → chuỗi biển số và trạng thái.
“End-to-end” là luồng suy luận hai giai đoạn hoàn chỉnh; hai mạng được huấn luyện riêng.
Hai metric chính là **CER micro** và **End-to-End Accuracy trên toàn bộ ảnh**.

## Trạng thái thực tế

Cập nhật phần D ngày 16/12/2026: pipeline frozen B/C đã chạy test đủ **500 ảnh**,
E2E **454/500 (90,8%)**, CER **82/3.500 (2,3429%)**. Có demo ảnh đơn/batch offline,
latency 200 ảnh dev, strata và audit toàn bộ 46 lỗi. Xem [bàn giao D](handoff/W4_D.md),
[cách chạy demo](demo/README.md) và [bằng chứng G4](reports/w4-d/g4-evidence.json).
Báo cáo đồ án, slide và kịch bản demo được để lại theo yêu cầu người dùng.

Đã tạo bộ kế hoạch tiếng Việt, schema, config/template, Protocol Python và công cụ kiểm tra/xuất PDF.
Đã triển khai công cụ phần A: parser CCPD, dedup/group split, xuất nhãn YOLO/GT crops,
charset/preprocessing, metric nền tảng, CLI audit/prepare và notebook Kaggle tự chứa code.
Đã kiểm tra các ZIP dữ liệu thật được tạo trên Kaggle: 5.000 train, 500 dev, 500 test;
17.510 artifact khớp checksum và sample loading đạt. QA100 được tái tạo từ xác nhận của người
kiểm và log trước sau khi mất session; đây không phải một lần kiểm trực quan mới.
Xem [biên bản bàn giao A](handoff/W1_A_to_B.md) và [kiểm tra phía A](reports/data-v1/local-verification.json).
Lead đã bỏ thủ tục xác nhận người nhận ngày 11/12/2026: B/C có thể dùng train/dev Version 1 ngay;
notebook kiểm nhận và `recipient-smoke.json` là tùy chọn. Báo cáo nghiệm thu cũ giữ nguyên bằng chứng tại thời điểm tạo.
Dataset train/dev đã chốt theo thông tin chủ sở hữu: [alpr-train-dev-v1, Version 1](https://www.kaggle.com/datasets/minh3m25/alpr-train-dev-v1).
Dataset test riêng cho A/D: [minh3m25/alpr-test, Version 1](https://www.kaggle.com/datasets/minh3m25/alpr-test), đang Private.
Chủ sở hữu xác nhận đã cấp Can administrate cho `champer011`; khuyến nghị đổi thành Can view.
Còn chờ người nhận xác nhận truy cập và chạy thử từ tài khoản của mình.
Notebook A đã thống nhất toàn bộ quy trình từ archive Kaggle đến hai gói bàn giao, có checkpoint,
kiểm thử nhúng, QA100 và kiểm tra nghiệm thu; xem hướng dẫn Kaggle bên dưới.
Detector, CRNN, evaluator tích hợp và demo đã có code và checkpoint thật.
Dataset, checkpoint và ZIP được giữ ngoài Git. Số đo dev nằm trong `reports/w3-pipeline`;
số đo test và latency tổng hợp nằm trong `reports/w4-d`. Template kế hoạch vẫn giữ null
để phân biệt với bằng chứng thực nghiệm; không dùng template làm trạng thái hiện tại.
Xem [hướng dẫn A trên Kaggle](docs/plan/A-kaggle-quickstart.md) để kiểm nguồn và chuẩn bị dữ liệu.

## Đọc và giao việc

**B/C bắt đầu tại [hướng dẫn nhận dữ liệu](handoff/BC_START_HERE.md).** Gắn Dataset train/dev Version 1
trên Kaggle hoặc tải/giải nén trên local để bắt đầu làm việc.
[BC_receive_data.ipynb](notebooks/BC_receive_data.ipynb) là công cụ kiểm nhận tùy chọn. Dataset links được chốt tại
[kaggle-datasets.json](manifests/data-v1/kaggle-datasets.json); giá trị null nghĩa là chưa được cung cấp.

1. [Mục lục kế hoạch](docs/plan/README.md) và [tổng quan](docs/plan/00-project-overview.md).
2. [Gate G1–G4](docs/plan/05-weekly-goals-and-benchmarks.md): benchmark là cam kết nghiệm thu;
   lịch/task chỉ là gợi ý. Không nghiệm thu bằng việc tick backlog.
3. [Hợp đồng và bàn giao](docs/plan/06-data-contract-and-handoffs.md),
   [JSON Schema](docs/plan/data-contract.json), [kiến trúc CRNN/CTC](docs/plan/08-architecture-and-interfaces.md).
4. [Dataset và chống rò rỉ](docs/plan/07-dataset-and-evaluation-protocol.md),
   [tài nguyên/rủi ro](docs/plan/09-resources-and-risks.md), [lệnh và trạng thái](docs/plan/10-reproduction-and-status.md).

[PDF kế hoạch tổng hợp — 38 trang](reports/plan/ALPR-Implementation-Plan.pdf) đã được xuất;
[biên bản kiểm tra](docs/plan/validation-report.md) ghi rõ phạm vi đã xác minh.

| Tuần | Chủ sở hữu | Bàn giao chính | Giờ công |
| --- | --- | --- | --- |
| 1 | A | Parser, split, crop, charset, QA, evaluator metric dùng chung | 34 + 6 dự phòng |
| 2 | B | YOLO baseline, detect(), predicted dev crops, detector manifest | 34 + 6 dự phòng |
| 3 | C | CRNN + greedy CTC, recognize(), predict(), pipeline gọi được và freeze | 34 + 6 dự phòng |
| 4 | D | Demo ảnh đơn/batch, test cuối, phân tích lỗi, báo cáo, release | 34 + 6 dự phòng |

Chưa ấn định ngày bắt đầu. Hai giờ kiểm nhận đầu tuần nằm trong ngân sách của người nhận.
D nhận pipeline đã ghép từ C. Không mặc định người trước hỗ trợ ngoài tuần của mình.

## Công cụ chạy ngay

Chạy tại root repo, Python >=3.11 cho công cụ tài liệu (đã kiểm với Python 3.14).
Môi trường huấn luyện dự kiến dùng Python 3.11 riêng; chưa xác minh dependency training.

```powershell
python -m pip install -r requirements-docs.txt
python -X utf8 scripts/validate_plan.py
python -X utf8 docs/plan/build_plan.py --check
python -X utf8 docs/plan/build_plan.py
```

Lệnh cuối tạo PDF thật khi có ReportLab và font Unicode; xem [hướng dẫn tái lập](docs/plan/10-reproduction-and-status.md).
CLI `alpr.cli` có `audit-source` và `prepare-data`; các subcommand model trong kế hoạch
vẫn là giao diện dự kiến. Dùng `scripts/demo.py`, `scripts/evaluate_test.py`,
`scripts/benchmark_d.py`, `scripts/analyze_d.py`, `scripts/verify_d_release.py` cho phần D
đã triển khai. `prepare-data` dùng cờ trực tiếp, chưa hỗ trợ `--config`.

## Cấu trúc

```text
docs/plan/       kế hoạch, gate, hợp đồng, config và template
src/alpr/       data, detector, CRNN, pipeline, evaluator và demo offline
configs/        chỉ dẫn cấu hình runtime; mẫu chuẩn ở docs/plan/config/
scripts/        validator bộ kế hoạch đã triển khai
tests/          kiểm thử code phần A, phục hồi QA và công cụ kiểm nhận
data/           raw, processed, splits, crops; dữ liệu local bị Git bỏ qua
evaluation/     nhãn/evaluator tách khỏi runtime
manifests/      metadata release data-v1 và checksum thật; link dataset nhóm chờ cập nhật
handoff/        biên bản bàn giao thật theo tuần
reports/        QA, báo cáo và PDF kế hoạch
demo/           hướng dẫn CLI ảnh đơn/batch xuất gallery HTML, CSV và JSON
artifacts/      checkpoint B/C local đã kiểm hash, bị Git bỏ qua
```

Nguồn chính thức: [CCPD](https://github.com/detectRecog/CCPD),
[YOLOv8](https://docs.ultralytics.com/models/yolov8/),
[CRNN](https://arxiv.org/abs/1507.05717).
MVP chọn CCPD2019 Base với custom split theo nhóm biển số; không tự nhận tương đương benchmark chính thức.
Không commit dataset/checkpoint. [Nhật ký quyết định](docs/plan/decision-log.md) ghi các giả định trước khi xem test.
