# Trạng thái thư mục

`test_data_a.py` có kiểm thử tổng hợp cho phần A: parser (gồm 12 ca lỗi), charset,
CTC target lengths, pixel hash, crop/preprocess, BK-tree/group split, leakage,
metrics, source audit và xuất bundle train/dev tách test kèm schema/hash/loader checks.

`test_a_workflow.py` kiểm pool ZIP/TAR.XZ, đo archive hash, khôi phục sau gián đoạn,
giữ ID/split/QA khi chạy lại, kiểm toàn vẹn và đóng gói riêng train-dev/test.
`test_notebook_bootstrap.py` kiểm kernel cache; `test_a_notebook_execution.py` chạy mọi cell
trên archive tổng hợp (cần IPython), gồm bộ tự kiểm thử được nhúng trong notebook.

```powershell
python -m pip install -r requirements-test.txt
python -m pip install -e .
python -m pytest -q
```

Đây là code verification; không thay QA100 ảnh thật, nguồn/checksum hoặc G1 sign-off.
Xem [đặc tả](../docs/plan/11-test-specification.md) cho phần kiểm thử model/integration còn lại.

`test_a_qa_recovery.py` kiểm phục hồi theo xác nhận rõ ràng, checksum/snapshot đúng,
giữ Input gốc và từ chối kết quả mâu thuẫn. `test_handoff_verification.py` kiểm ZIP thật/giả lập,
sample loading, từ chối ZIP thay đổi hoặc đường dẫn không an toàn.
Bằng chứng dữ liệu thật phía A nằm ở `reports/data-v1/local-verification.json`;
không trình bày kết quả đó là Khôi đã kiểm nhận hoặc model đã được huấn luyện.
