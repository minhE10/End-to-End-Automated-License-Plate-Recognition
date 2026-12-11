# Hướng dẫn B/C nhận dữ liệu và bắt đầu công việc

A đã chia sẻ dataset train/dev cho B và C. Theo quyết định của lead ngày 11/12/2026,
B/C được tải hoặc gắn **Version 1 và bắt đầu sử dụng ngay** trên Kaggle hoặc local.
Không bắt buộc chạy notebook kiểm nhận, gửi `recipient-smoke.json` hoặc ký xác nhận trước khi làm việc.

**Luồng nhanh:** mở dataset → gắn Input trên Kaggle hoặc tải/giải nén trên local →
B bắt đầu mục 5, C bắt đầu mục 6. Mục 2–4 chỉ dành cho người muốn chạy kiểm nhận bổ sung.

## 1. Các link cần dùng

| Nội dung | Link / phiên bản |
| --- | --- |
| Dữ liệu đã xử lý | [minh3m25/alpr-train-dev-v1](https://www.kaggle.com/datasets/minh3m25/alpr-train-dev-v1), **Version 1** |
| Notebook kiểm nhận tùy chọn | [BC_receive_data.ipynb trên main](https://github.com/minhE10/End-to-End-Automated-License-Plate-Recognition/blob/main/notebooks/BC_receive_data.ipynb) |
| Nhánh code bắt đầu | `main` — phần A đã merge qua PR #1 |
| Nơi gửi lỗi hoặc kết quả tùy chọn | Bình luận tại [PR #1 đã merge](https://github.com/minhE10/End-to-End-Automated-License-Plate-Recognition/pull/1) hoặc kênh nhóm |
| Hợp đồng dữ liệu/API | [Data contract](../docs/plan/06-data-contract-and-handoffs.md), [Architecture/API](../docs/plan/08-architecture-and-interfaces.md) |

Dataset này gồm **5.000 ảnh train và 500 ảnh dev**, đã có nhãn YOLO, GT crops và charset.
B/C không cần tải CCPD2019 gốc hoặc chạy lại notebook của A. Chỉ gắn/tải bộ train/dev;
test do A/D giữ riêng. Version 1 ở đây là phiên bản dataset đã xử lý.

Để dùng ngay trên Kaggle: tạo notebook train của mình, chọn **Add Input** và gắn dataset trên,
Version 1. Trên local: tải Version 1 và giải nén đến khi thấy bundle root có
`bundle-metadata.json`, `annotations/`, `images/`, `labels/`, `consumer-code/`.
Giữ nguyên cây thư mục; đọc đường dẫn crop từ JSONL. Tự cài framework train phù hợp cho phần B/C.

## 2. Kiểm nhận trên Kaggle — tùy chọn

1. Đăng nhập tài khoản Kaggle của mình, mở link dataset và kiểm tra xem được dữ liệu.
   Nếu bị từ chối truy cập, gửi username Kaggle cho A kiểm tra quyền.
2. Mở notebook ở link trên GitHub, bấm **Download raw file** để tải `.ipynb`.
   Lấy notebook từ nhánh **`main`** theo link ở mục 1; không cần chuyển sang nhánh cũ của A.
3. Tạo notebook Kaggle mới → **File → Import Notebook** → tải file vừa nhận lên.
4. Chọn **CPU**. Notebook kiểm nhận không cần GPU hoặc Internet.
5. **Add Input** → thêm `minh3m25/alpr-train-dev-v1`; kiểm tra phiên bản đang gắn là **1**.
   Không thêm CCPD2019 gốc, notebook output của A hoặc dataset test.
6. Ở cell cấu hình đầu tiên, điền tên người thực sự chạy:

   ```python
   RECEIVER_NAME = "Khôi"  # người C thay bằng tên của mình
   DATASET_URL = "https://www.kaggle.com/datasets/minh3m25/alpr-train-dev-v1"
   DATASET_VERSION = "1"
   BUNDLE_OVERRIDE = None
   ```

7. Bấm **Run All**. Kết quả cần đạt được mô tả ở mục 4.
8. Bấm **Save Version → Save & Run All**, chờ phiên bản chạy thành công.
   Mở phiên bản đã lưu, kiểm tra Output có `recipient-smoke.json`, tải file về rồi mới Stop Session.
   Nếu cần gửi link notebook private cho A, cấp quyền xem notebook riêng.

Save & Run All chạy lại notebook từ đầu trong session sạch và lưu output của phiên bản.
Tham khảo [Kaggle Notebook documentation](https://www.kaggle.com/docs/notebooks).

## 3. Kiểm nhận trên local — tùy chọn, thay cho mục 2

### 3.1. Chuẩn bị dữ liệu và môi trường

1. Đăng nhập Kaggle, tải đúng **Version 1** của dataset train/dev và giải nén toàn bộ.
   Nếu bên trong vẫn có `alpr-train-dev.zip`, giải nén tiếp file đó.
2. Giữ nguyên cây thư mục. Tìm thư mục chứa cùng lúc `bundle-metadata.json`,
   `split-manifest.json`, `charset.json`, `annotations/` và `consumer-code/`.
   Đây là **bundle root**, không phải thư mục `images/train`.
3. Dùng Python **3.11 trở lên**. Nếu chưa có repo, clone và lấy code bàn giao:

   ```powershell
   git clone https://github.com/minhE10/End-to-End-Automated-License-Plate-Recognition.git
   cd End-to-End-Automated-License-Plate-Recognition
   git switch main
   ```

   Nếu đã có repo, commit hoặc stash thay đổi đang làm trước khi đổi nhánh, rồi cập nhật:

   ```powershell
   git fetch origin
   git switch main
   git pull --ff-only origin main
   ```

   Nếu Git báo không thể fast-forward, dừng và gửi lỗi cho A để xử lý lịch sử nhánh;
   không dùng reset để ghi đè công việc. Ghi lại commit code dùng để kiểm nhận bằng `git rev-parse HEAD`.

4. Từ root repo, chạy các lệnh PowerShell sau. Dùng tên môi trường khác nếu thư mục này đã tồn tại:

   ```powershell
   python -m venv .venv-bc
   .\.venv-bc\Scripts\python.exe -m pip install -r requirements-data.txt jupyterlab ipykernel
   .\.venv-bc\Scripts\python.exe -m jupyterlab
   ```

   Trong JupyterLab, mở `notebooks/BC_receive_data.ipynb`. Dùng kernel của môi trường vừa tạo.
   Bước kiểm nhận chưa cần cài PyTorch/CUDA hoặc thư viện train YOLO.

### 3.2. Đổi đường dẫn trong bản notebook local

Ví dụ dữ liệu đã giải nén nằm dưới `D:/ALPR/train-dev-v1`. Thay bằng đường dẫn thật trên máy mình.

1. Điền tên, URL và Version 1 trong cell cấu hình như mục 2; giữ `BUNDLE_OVERRIDE = None`.
2. Trong cell kiểm nhận, tìm dòng:

   ```python
   input_root = Path("/kaggle/input")
   ```

   Thay bằng:

   ```python
   input_root = Path("D:/ALPR/train-dev-v1").resolve()
   assert input_root.is_dir(), f"Không tìm thấy thư mục dữ liệu: {input_root}"
   ```

   Chọn thư mục chỉ chứa một bản train/dev đã giải nén. Nếu chưa tìm được bundle,
   đặt `BUNDLE_OVERRIDE` thành đường dẫn **bundle root** tìm ở mục 3.1; vẫn giữ `input_root`
   trỏ đúng thư mục dữ liệu train/dev để kiểm tra Input.

3. Gần cuối cell, tìm dòng:

   ```python
   output = Path("/kaggle/working/recipient-smoke.json")
   ```

   Thay bằng:

   ```python
   output = Path("D:/ALPR/receipt/recipient-smoke.json")
   output.parent.mkdir(parents=True, exist_ok=True)
   ```

4. Restart kernel, chạy tất cả cell từ đầu. Giữ nguyên các kiểm tra hash, số lượng,
   split, charset và code snapshot. Không cài module `alpr` bất kỳ từ PyPI;
   notebook tự import code đã pin trong bundle.
5. Lưu notebook và giữ file `D:/ALPR/receipt/recipient-smoke.json` nếu muốn lưu bằng chứng hoặc gửi A.
   Chạy local không cần link notebook Kaggle; ghi rõ môi trường local nếu gửi kết quả.

## 4. Nhận biết kết quả và gửi lại A — tùy chọn

Nếu chọn kiểm nhận, mỗi người chạy bằng tên/tài khoản của mình. Khi đạt, notebook in JSON có:

```text
status: PASS
sample_loading.train.N: 5000
sample_loading.dev.N: 500
sample_loading.train.sampled_images: 8
sample_loading.dev.sampled_images: 8
ocr_numpy_batch_shape của mỗi split: [8, 1, 32, 160]
```

Đây là kiểm nhận split/charset/code và nạp mẫu ảnh, nhãn YOLO, crop/batch NumPy OCR.
Notebook không huấn luyện model và không kiểm mọi byte ảnh trong dataset.
A đã có kiểm tra toàn vẹn gói riêng; B/C vẫn cần thử batch bằng framework train của mình.

Nếu muốn gửi bằng chứng sau khi PASS, vào **Conversation** của [PR #1 đã merge](https://github.com/minhE10/End-to-End-Automated-License-Plate-Recognition/pull/1),
kéo file `recipient-smoke.json` vào ô bình luận, thêm nội dung dưới đây rồi bấm **Comment**:

```text
Tôi là [tên], phụ trách [B / C].
Đã truy cập dataset minh3m25/alpr-train-dev-v1, Version 1 bằng tài khoản của mình.
Đã chạy BC_receive_data.ipynb trên [Kaggle / local]: PASS.
Train/dev: 5000/500; OCR NumPy batch: [8, 1, 32, 160].
Đã đọc hướng dẫn và các giới hạn nguồn/QA recovery.
Xác nhận nhận bàn giao dữ liệu để triển khai phần việc.
Link notebook và version Kaggle: [...] / nếu local: Python, OS và ngày chạy.
Commit code đã dùng (nếu checkout repo): [...].
Đính kèm: recipient-smoke.json của tôi.
```

GitHub hỗ trợ đính kèm JSON trong bình luận PR:
[hướng dẫn đính kèm file](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/attaching-files).
Nếu không bình luận được, gửi file và nội dung xác nhận cho A qua kênh nhóm để A lưu bằng chứng.
PR #1 đã merge code; phần bình luận vẫn dùng được để gửi lỗi hoặc bằng chứng tùy chọn.
Lead đã bỏ yêu cầu xác nhận người nhận để bắt đầu train. Không gửi JSON không cản trở B/C sử dụng dữ liệu.
Nếu có kết quả kiểm nhận thực tế, A có thể lưu trong [biên bản tùy chọn](BC_receipt.md).

## 5. Người B — bắt đầu detector

| Việc | Đầu vào / đầu ra cần có |
| --- | --- |
| Nơi triển khai | `src/alpr/detection/`; notebook train và config do B bổ sung |
| Dữ liệu | `images/train`, `images/dev`, `labels/train`, `labels/dev` dưới bundle root |
| Nhãn | YOLO: `0 cx cy w h`, tọa độ normalized; một class `plate` |
| Cấu hình dữ liệu | Tạo `data.yaml` có `path` là bundle root tuyệt đối; `train: images/train`, `val: images/dev`, `names: {0: plate}` |
| Khởi đầu | Kiểm overlay bbox, thử một batch bằng framework YOLO, train thử ngắn và thử nạp lại checkpoint |
| Train và chọn model | Theo kế hoạch YOLOv8n; chỉ train trên train, chọn checkpoint/ngưỡng dựa trên dev |
| Bàn giao cho C | Hàm `detect()` theo API, checkpoint + SHA256, config, môi trường/lệnh chạy, metric dev, dev detections và predicted dev crops |

Predicted bbox phải trả về tọa độ pixel ảnh gốc sau khi undo letterbox.
Predicted crops giữ ID liên kết về ảnh cha và hash checkpoint detector.
Ghi cả ảnh không có detection; không âm thầm loại ảnh lỗi khi tính metric pipeline.
Phối hợp C về format đầu ra trước khi train dài; C có thể train OCR trên GT crops trong lúc chờ B.

## 6. Người C — bắt đầu OCR và pipeline

| Việc | Đầu vào / đầu ra cần có |
| --- | --- |
| Nơi triển khai | `src/alpr/recognition/` và `src/alpr/pipeline/`; notebook train/config do C bổ sung |
| Dữ liệu OCR | `annotations/train-crops.jsonl`, `annotations/dev-crops.jsonl`; đọc crop theo trường `path` tương đối bundle root |
| Nhãn ký tự | Dùng nguyên `charset.json`, chuẩn hóa NFC, CTC blank index = 0 |
| Preprocessing | Dùng code chung ở `consumer-code/src/alpr/data/preprocessing.py`; một mẫu float32 `[1,32,160]`, normalize về `[-1,1]` |
| Khởi đầu | Thử DataLoader và một batch CRNN/CTC bằng framework train, kiểm target/blank/length và thử decode |
| Train và đánh giá | Train GT train crops; đánh giá OCR trên GT dev crops, sau đó pipeline trên ảnh dev qua detector B |
| Bàn giao cho D | Hàm `recognize()`/`predict()` theo API, checkpoint + SHA256, charset, config/env/lệnh chạy, kết quả dev và ví dụ inference |

OCR theo kế hoạch CRNN (CNN + BiLSTM + CTC), greedy decoding; giữ preprocessing nhất quán giữa train/inference.
Phân biệt kết quả OCR trên GT crops với kết quả pipeline dùng predicted crops.
Luồng inference nhận pixel ảnh → detector B → crop → OCR; không lấy GT bbox/text để sinh dự đoán.

## 7. Quy tắc làm việc và các lỗi thường gặp

- Giữ nguyên split, sample ID, charset và code dữ liệu đã pin. Không chia lại train/dev hoặc lấy dev làm train.
- Git giữ code, config, notebook đã xóa outputs nhạy cảm, log/metric nhỏ và biên bản.
  Dữ liệu ảnh, ZIP và checkpoint lưu ngoài Git; bàn giao bằng link/version kèm checksum.
- B/C tạo nhánh làm việc riêng từ `main` đã cập nhật: B dùng `feat/b-detector`,
  C dùng `feat/c-ocr-pipeline` (hoặc nhánh riêng đã thống nhất với nhóm).
  Nếu nhánh đã tồn tại, tiếp tục nhánh đó và đồng bộ với `main` thay vì tạo lại.
  Gửi PR vào `main`; chốt người phụ trách các file dùng chung trước khi sửa.
- Repo hiện có code dữ liệu A; detector, CRNN và pipeline còn là khung cần B/C triển khai.
  Không có lệnh train hoàn chỉnh sẵn trong notebook kiểm nhận.
- QA100 được tái tạo theo xác nhận người kiểm và log trước khi mất session; không phải file nhập gốc
  hoặc lần kiểm trực quan mới. Nguồn là mirror CCPD đã pin hash, chưa chứng minh byte-identical với bản gốc.
  Xem [biên bản A](W1_A_to_B.md) và [audit QA recovery](../reports/data-v1/qa-recovery.json).

| Lỗi | Cách xử lý |
| --- | --- |
| Không thấy dataset private | Đúng tài khoản đã được share; báo A username nếu vẫn không truy cập được |
| Tìm được 0 bundle | Kiểm tra đã giải nén ZIP, đúng Input/thư mục, có `bundle-metadata.json` và `annotations/train-samples.jsonl` |
| Tìm được nhiều bundle | Bỏ bản dữ liệu thừa hoặc đặt `BUNDLE_OVERRIDE` đúng bundle root |
| Input chứa `test-samples.jsonl` | Gỡ bộ test/output của A, chỉ giữ train/dev; không bỏ kiểm tra này |
| `No module named numpy` / `PIL` | Chọn đúng kernel và cài `requirements-data.txt` vào chính môi trường đó |
| Module `alpr` cũ trong RAM | Restart kernel, chạy lại từ đầu với consumer code trong bundle |
| Sai checksum/split/charset hoặc thiếu file | Dừng kiểm nhận, gửi traceback cho A; tải lại đúng Version 1, không sửa expected hash để vượt kiểm tra |
| Mất file sau Stop Session | Kaggle: mở output của version đã lưu thành công; nếu chưa lưu thì chạy lại notebook kiểm nhận |

Khi báo lỗi, gửi: tên/vai trò, Kaggle hay local, dataset/version, đường dẫn bundle,
cell lỗi và toàn bộ traceback. Khi chuẩn bị train, nên thử nạp một batch và xem vài ảnh/nhãn
để phát hiện sai đường dẫn hoặc sai cấu hình; không cần gửi JSON hay chờ A duyệt để bắt đầu.
