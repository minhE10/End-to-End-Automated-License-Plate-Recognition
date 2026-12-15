# Pipeline phần C

`PlatePipeline(detector, recognizer, run_id).predict(RuntimeImage(...))` nhận ảnh RGB, chọn detection theo score rồi cắt biển ở tọa độ ảnh gốc, gọi OCR và trả trạng thái cho từng ảnh. Detector cần thực hiện NMS trước khi trả danh sách ứng viên.

Chạy evaluator bằng lệnh trong [hướng dẫn OCR](../recognition/README.md). Kết quả OCR trên GT dev và tình trạng bàn giao được ghi trong [báo cáo phần C](../../../handoff/W3_C_OCR.md).

