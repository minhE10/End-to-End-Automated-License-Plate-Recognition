"""Build a self-contained recovery notebook without changing the original snapshot."""
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]


def build():
    helpers = runpy.run_path(str(ROOT / "scripts/build_a_notebook.py"))
    markdown, code = helpers["markdown"], helpers["code"]
    original = json.loads((ROOT / "notebooks/A_data_preparation.ipynb").read_text(encoding="utf-8"))
    bootstrap = next(cell for cell in original["cells"] if cell["id"] == "a-bootstrap")
    cells = [markdown("""# Khôi phục QA100 và hai ZIP — theo xác nhận của người A

Notebook này dành riêng cho bộ dữ liệu và log bạn đã cung cấp ngày 10/12/2026.
Bạn đã xác nhận: cả 100 biển số khớp parser, bbox đều đúng, nhưng file bị mất sau Stop Session.
Kết quả sẽ ghi rõ **khôi phục từ xác nhận và log cũ**, không phải lấy lại file nhập gốc hoặc kiểm trực quan mới.

**Cách dùng:** gắn **Output đã lưu của `minh3m25/ccpd-test`** làm Input. Không cần gắn archive CCPD2019.
Giữ notebook private. Chọn **Save Version → Save & Run All** để chạy và lưu output trong phiên bản hoàn tất.
Không có upload, huấn luyện, quét archive hoặc tự xác nhận Khôi đã nhận dữ liệu.
"""), bootstrap,
             code('''# Được đặt True theo yêu cầu khôi phục rõ ràng của bạn trong cuộc trò chuyện.
RECOVERY_CONFIRMED = True
# Đây là nhãn người xác nhận khôi phục; tên người kiểm gốc không được suy đoán.
RECOVERY_REVIEWER = "minh3m25 (user-confirmed recovery in chat)"
'''),
             code((ROOT / "scripts/restore_confirmed_a_qa.py").read_text(encoding="utf-8"))]
    cells.append(markdown("""## Lấy kết quả từ phiên bản đã lưu

Đợi **Save & Run All** hoàn tất thành công, mở phiên bản đó và vào **Output**:

`alpr_A/exports/alpr-data-v1/`

- `alpr-train-dev.zip`: cho B/C.
- `alpr-test-private.zip`: cho D, giữ riêng.
- `alpr-A-recovery-evidence.zip`: bản sao nhỏ chứa QA đã tái tạo, bằng chứng và biên bản; người A giữ.
- `packages.json`: checksum/dung lượng hai gói dữ liệu.

`all_zip_bytes_match_prior_run: true` nghĩa là hai ZIP tái tạo có checksum giống bản trước.
Nếu giá trị false, xem `recovery-result.json`; không gọi chúng là bản giống byte khi chưa kiểm tra.
G1 vẫn CHƯA ĐẠT đến khi Khôi kiểm tra và xác nhận nhận dữ liệu.
"""))
    for index, cell in enumerate(cells):
        if cell is not bootstrap:
            cell["id"] = f"a-recovery-{index}"
    result = {"cells": cells, "metadata": {**original["metadata"],
              "alpr_notebook_version": "A-CONFIRMED-QA-RECOVERY-1.0"},
              "nbformat": 4, "nbformat_minor": 5}
    target = ROOT / "notebooks/A_restore_confirmed_QA.ipynb"
    target.write_bytes((json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(target)


if __name__ == "__main__":
    build()
