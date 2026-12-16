# Demo ALPR offline — ảnh đơn và batch

Chạy từ gốc repo hoặc thư mục `runtime` trong gói nộp. Python 3.12 trên Windows,
checkpoint detector và OCR ở `artifacts/detector/best.pt`, `artifacts/ocr/best.pt`.

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-d-windows-cpu.txt
& .\.venv\Scripts\python.exe scripts/demo.py path/to/photo.jpg --output outputs/single
& .\.venv\Scripts\python.exe scripts/demo.py --input-dir path/to/images --output outputs/batch
```

Mỗi lượt chạy dùng thư mục output mới. Mở `index.html` để xem ảnh khoanh bbox,
crop, chuỗi OCR, detection score, OCR confidence, trạng thái và lỗi. Có `predictions.csv`
và `predictions.json` để đối chiếu. Batch đọc mọi file trực tiếp trong thư mục, giữ đủ
một kết quả cho mỗi đầu vào, gồm cả file không đọc được. Chạy CPU mặc định;
`--device cuda` chỉ dùng khi đã cài PyTorch CUDA phù hợp.

Inference bị chặn mạng trong tiến trình Python; không tự tải checkpoint. Sai hash
checkpoint làm lệnh dừng trước khi xử lý ảnh. `no_detection`, `low_confidence`,
`invalid_input`, `crop_error`, `ocr_empty`, `ocr_error`, `runtime_error` hiện riêng.
Điểm OCR không được hiệu chỉnh thành xác suất đọc đúng. Tên file chỉ để hiển thị;
model chỉ nhận pixel RGB và ID vô danh do demo tạo.

Gói nộp có ba fixture tại `samples`: `valid.jpg`, `blank.png`, `broken.jpg`.
Từ thư mục `runtime`:

```powershell
& .\.venv\Scripts\python.exe scripts/demo.py --input-dir samples --output outputs/fixtures
```

Demo là CLI xuất bộ kết quả HTML offline. Thời gian từng ảnh trong demo gồm cả
khởi động lạnh nếu đó là lần suy luận đầu tiên; dùng `latency.csv` của benchmark
20 warmup + 200 lượt đo để so sánh tốc độ ổn định.
