# Xác nhận của người nhận — TÙY CHỌN

Theo quyết định của lead ngày 11/12/2026, B/C được sử dụng dataset train/dev Version 1 ngay,
không bắt buộc gửi `recipient-smoke.json` hoặc điền file này. Mẫu dưới đây chỉ dùng nếu
người nhận muốn lưu bằng chứng kiểm tra; chưa có xác nhận thực tế không đồng nghĩa dữ liệu bị chặn sử dụng.

Đây là phần để người thực sự nhận dữ liệu điền. Người A hoặc trợ lý không ký thay người nhận.

- Người nhận / vai trò: Khôi / B — chưa xác nhận username.
- Commit code đã checkout: chưa ghi.
- Dataset train/dev: https://www.kaggle.com/datasets/minh3m25/alpr-train-dev-v1 — Version 1.
- Thời điểm kiểm nhận: chưa ghi.
- File `recipient-smoke.json`: chưa gửi.

## Checklist người nhận

- [ ] Đăng nhập tài khoản của mình và truy cập được Dataset train/dev private.
- [ ] Gắn đúng version và chạy `BC_receive_data.ipynb` thành công.
- [ ] Train/dev có 5.000/500 ảnh; split/charset/code snapshot khớp release.
- [ ] Nạp được ảnh, nhãn YOLO và batch OCR NumPy; không có test gold trong Input.
- [ ] Đã đọc hướng dẫn B/C, QA recovery và các giới hạn nguồn.
- [ ] Xác nhận nhận bàn giao hoặc ghi lỗi cụ thể cần A xử lý.

Chữ xác nhận / ngày / URL kết quả: **CHƯA CÓ**.

Chỉ ghi `RECIPIENT_CONFIRMED=True` khi thực sự có xác nhận; không ghi PASS thay cho việc miễn thủ tục.
Các báo cáo nghiệm thu cũ giữ nguyên trạng thái tại thời điểm tạo và không ngăn B/C bắt đầu công việc.
Nếu cần kiểm batch huấn luyện YOLO/CRNN thực tế, người B/C bổ sung kiểm tra framework đó riêng.
