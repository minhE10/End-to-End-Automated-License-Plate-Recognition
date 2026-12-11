# Nhận bàn giao dữ liệu A → B/C

**B/C bắt đầu tại [hướng dẫn từng bước cho Kaggle và local](BC_START_HERE.md).**

Release hiện tại: **alpr-data-v1**, train 5.000 / dev 500; test 500 chỉ A/D giữ.
Đọc [biên bản thật](W1_A_to_B.md), [kết quả kiểm tra phía A](../reports/data-v1/local-verification.json)
và [metadata dataset Kaggle](../manifests/data-v1/kaggle-datasets.json).
Dataset train/dev: [minh3m25/alpr-train-dev-v1](https://www.kaggle.com/datasets/minh3m25/alpr-train-dev-v1),
**Version 1** do chủ sở hữu cung cấp. Dataset test đã tạo và đang Private:
[minh3m25/alpr-test, Version 1](https://www.kaggle.com/datasets/minh3m25/alpr-test).
Chủ sở hữu đã xác nhận cấp quyền cho D; truy cập và chạy thử từ tài khoản người nhận còn chờ xác nhận.

## B/C bắt đầu

1. A đã chia sẻ Dataset train/dev; B/C dùng đúng **Version 1**.
2. Kaggle: gắn dataset làm Input trong notebook train. Local: tải và giải nén, giữ nguyên cấu trúc.
3. B dùng ảnh/nhãn YOLO; C dùng GT crops/charset/preprocessing theo hướng dẫn bên dưới.
4. B/C có thể bắt đầu sử dụng ngay. Theo quyết định của lead ngày 11/12/2026,
   không cần gửi `recipient-smoke.json`, ký biên bản hay chờ xác nhận trước khi làm việc.

[Notebook kiểm nhận](../notebooks/BC_receive_data.ipynb) và [biên bản](BC_receipt.md)
được giữ như công cụ tùy chọn. Nên thử nạp một batch trong bước chuẩn bị train của mỗi người.

## Người B — detector

- Dùng `images/train`, `images/dev`, `labels/train`, `labels/dev`, một class `plate`.
- Tạo `data.yaml` theo đường dẫn mount thực tế; train/val giữ nguyên split A.
- Kiểm overlay nhãn trước khi train. Không tạo lại split hoặc đổi ID ảnh.
- Kết thúc phần B: checkpoint/hash, config/env, metric dev và predicted dev crops cho C.

## Người C — OCR và pipeline

- Đọc `annotations/train-crops.jsonl`, `annotations/dev-crops.jsonl`; đường dẫn crop tương đối bundle.
- Dùng `charset.json` và `consumer-code/src/alpr/data/preprocessing.py` đã chốt.
- Crop RGB → grayscale/resize/pad/normalize → float32 `[1,32,160]`.
- Không thay charset hoặc CTC blank index; nhận predicted dev crops từ B để đánh giá pipeline.

## Người D — test cuối

Dataset test đã tạo tại [minh3m25/alpr-test](https://www.kaggle.com/datasets/minh3m25/alpr-test),
chủ sở hữu `minh3m25`; ảnh chụp do chủ sở hữu gửi cho thấy trạng thái **Private**.
Chủ sở hữu xác nhận **Version 1**, đã thêm **`champer011`** với quyền **Can administrate**.
Khuyến nghị đổi quyền của D thành **Can view** vì D chỉ cần đọc dữ liệu; không thêm B/C.
Đối chiếu checksum ở [packages.json](../manifests/data-v1/packages.json).
URL và Version 1 đã ghi trong metadata theo thông tin chủ sở hữu.
Không gắn test vào notebook B/C. D xác nhận mở được dataset từ tài khoản của mình.
D chỉ dùng test cho đánh giá mô hình sau khi freeze model/config.

## Kiểm tra lại ZIP ở phía A

Sau khi cài `requirements-data.txt`, chạy từ root repo:

```powershell
python scripts/verify_handoff_packages.py --train-zip <train.zip> --test-zip <test.zip> --evidence-zip <evidence.zip> --output reports/data-v1/local-verification.json
```

Lệnh đọc ZIP trực tiếp, kiểm mọi artifact trong inventory, split và nạp 10 mẫu train +10 dev.
Không cần giải nén ảnh test vào repo. Kết quả phía A không thay bằng chứng tài khoản người nhận.

## Lưu và chia sẻ

GitHub giữ code, notebook đã xóa outputs và metadata nhỏ. Kaggle giữ dữ liệu private.
Notebook xử lý/khôi phục A và gói evidence đầy đủ vẫn private vì môi trường A chứa test gold.
W2_B_to_C và W3_C_to_D sẽ được tạo sau khi các phần tương ứng có artifact thật.
