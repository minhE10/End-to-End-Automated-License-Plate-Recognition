# A → B: biên bản dữ liệu

**Cập nhật quy trình ngày 11/12/2026:** lead cho phép B/C sử dụng train/dev Version 1 ngay,
miễn yêu cầu gửi `recipient-smoke.json` hoặc ký xác nhận trước khi bắt đầu.
Các trạng thái G1/xác nhận dưới đây là bản ghi nghiệm thu trước quyết định này, không phải điều kiện chặn sử dụng.
Không thay đổi kết quả kiểm tra kỹ thuật hoặc ghi nhận thay người nhận.

- G1: CHƯA ĐẠT
- Sẵn sàng người nhận chạy smoke: True
- Người nhận: Khôi
- Đã xác nhận nhận: False
- Train/dev/test: {'train': 5000, 'dev': 500, 'test': 500}
- QA đúng: 100/100
- Nguồn/version: https://www.kaggle.com/datasets/binh234/ccpd2019 / 1
- Archive SHA256: e4fd23c9f289c9e5404d9b25da6b2453714150c71b8804c7e96b9d94debcb44e
- Data manifest SHA256: 25259a911376b898498615d9811826e7127c6e045941f86933a8f381adc640b2
- Split manifest SHA256: 64144acff07c9a4bd55fb54d4bb6542258314416b4e9789897a09c5ba5d1d91b

B/C nhận gói train-dev; test-private giữ riêng cho D sau model/config freeze.
YOLO: images/train, images/dev, labels/train, labels/dev; tạo YAML với mount thực tế.
OCR: annotations/train-crops.jsonl và dev-crops.jsonl; crop RGB + shared preprocess.
Người nhận kiểm hash, overlay bbox, load một batch và đối chiếu charset.

Nguồn là mirror Kaggle đã pin hash; chưa chứng minh giống byte phân phối gốc.
Chưa huấn luyện detector/CRNN. CER/E2E/mAP/latency mô hình: CHƯA ĐO.
Dataset train/dev: https://www.kaggle.com/datasets/minh3m25/alpr-train-dev-v1 — Version 1, theo chủ sở hữu.
Dataset test: https://www.kaggle.com/datasets/minh3m25/alpr-test — Private, Version 1 theo chủ sở hữu; đã cấp Can administrate cho D `champer011`.
Known issues: Khuyến nghị đổi quyền của D thành Can view; người nhận chưa xác nhận truy cập và chạy thử từ tài khoản của mình. G1 vẫn CHƯA ĐẠT.

QA recovery: reconstructed from the user's confirmation and prior successful log. Original review input file/timestamps were lost. See [qa-recovery.json](../reports/data-v1/qa-recovery.json).

## Bắt đầu kiểm nhận

- [Hướng dẫn B/C và D](README.md).
- [Dataset URLs và version đã xử lý](../manifests/data-v1/kaggle-datasets.json): null nghĩa là chưa được cung cấp.
- [Notebook B/C kiểm nhận](../notebooks/BC_receive_data.ipynb).
- [Kiểm tra byte/inventory và sample loading phía A](../reports/data-v1/local-verification.json): PASS, 17.510 artifact.
- [Xác nhận người nhận](BC_receipt.md): chưa ký; không suy ra việc Khôi đã nhận từ kết quả kiểm tra phía A.
