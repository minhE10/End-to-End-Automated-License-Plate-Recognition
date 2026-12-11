# Notebook A trên Kaggle

Quy trình chuẩn dùng [A_data_preparation.ipynb](../../notebooks/A_data_preparation.ipynb).
Notebook tự chứa code, schema và kiểm thử. Gắn dataset `binh234/ccpd2019` chứa
`CCPD2019.tar.xz`, chọn CPU và điền SOURCE_VERSION theo phiên bản nguồn thật.

## Quy trình chuẩn

1. Giữ quota train/dev/test 5.000/500/500, pool 10.000; chạy fixture và xem mẫu nguồn.
2. Quét toàn archive để chọn pool theo seeded name hash và đo SHA256; không lấy riêng ảnh đầu.
3. Parser, dedup/group split, xuất nhãn YOLO và RGB GT crops; giữ ID/split đã chốt.
4. Kiểm checksum/schema/ID/FK/YOLO/crop/charset và nạp mẫu thử.
5. QA100: 80 random +20 biển nhỏ từ train/dev. Đọc ảnh độc lập, nhập text, bbox và tên người kiểm;
   lưu từng trang 0–9. Không tự đánh dấu đúng; mẫu lỗi phải được xử lý có phiên bản.
6. Sau khi kiểm nguồn/version/điều kiện sử dụng, đặt SOURCE_REVIEWED=True ở nghiệm thu.
7. Xuất ZIP train/dev cho B/C và ZIP test riêng cho D. Chỉ xác nhận người nhận khi họ đã chạy thật.

## Lưu trước khi dừng session

Sau QA và sau khi tạo ZIP, lưu phiên bản **kèm output files** và đợi hoàn tất.
Quick Save cần bật lưu output trong Advanced Settings. Save & Run All tạo session mới,
không tự mang widget/file của session Edit sang. Link tải từ session cũ có thể hết hiệu lực.
Giữ notebook A private vì output còn test gold; không đưa toàn bộ output A cho B/C.

## Tiếp tục sau gián đoạn

Kiểm working trước. Nếu mất file, gắn Output đã lưu làm Input rồi sao chép bundle về working.
Chạy bootstrap và cấu hình release cũ; QA còn cần display/HTML/FileLink, qa_status và selfchecks.
Bundle hoàn chỉnh có thể tiếp tục QA/nghiệm thu mà không quét source pool.
Ngắt giữa TAR.XZ vẫn phải giải mã lại phần nén trước checkpoint. Thay nguồn/quota/snapshot sau
freeze phải dùng release mới. Chỉ ghi review vào working, không ghi vào Input read-only.

## Khôi phục sự cố đã xác nhận

[A_restore_confirmed_QA.ipynb](../../notebooks/A_restore_confirmed_QA.ipynb) chỉ nhận dataset có
checksum khớp log ngày 10/12/2026 và xác nhận rõ ràng rằng người dùng đã kiểm đủ 100 mẫu.
Gắn Output đã lưu của minh3m25/ccpd-test; chọn Save Version → Save & Run All.
Notebook tái tạo review từ xác nhận và log cũ, ghi audit; không tuyên bố lấy lại keystroke gốc
hoặc thực hiện kiểm trực quan mới. Hai ZIP được so checksum với bản trước.

Đầu ra tại `/kaggle/working/alpr_A/exports/alpr-data-v1/`: alpr-train-dev.zip,
alpr-test-private.zip, packages.json và gói evidence nhỏ nếu khôi phục.

B/C đọc [hướng dẫn nhận](../../handoff/README.md) và dùng
[BC_receive_data.ipynb](../../notebooks/BC_receive_data.ipynb). Dataset đã xử lý có URL/version
riêng với nguồn CCPD2019. Model metrics vẫn chưa đo.

Tái tạo notebook chuẩn: `python scripts/build_a_notebook.py`.
Không thay bootstrap gốc khi khôi phục release đã chốt snapshot.
