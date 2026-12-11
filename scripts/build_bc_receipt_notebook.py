"""Build a receiver notebook that uses only the shared train/dev Kaggle Dataset."""
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]


def build():
    helpers = runpy.run_path(str(ROOT / 'scripts/build_a_notebook.py'))
    md, code = helpers['markdown'], helpers['code']
    cells = [md('''# B/C — kiểm nhận dữ liệu alpr-data-v1

Gắn **Dataset train/dev đã xử lý** làm Input. Điền tên, URL và phiên bản dataset bên dưới.
Chọn CPU; không cần Internet hoặc GPU. Notebook kiểm frozen split/charset, nạp ảnh và nhãn YOLO,
và tạo batch OCR bằng preprocessing chung. Không huấn luyện model và không tự ký nhận G1.
Sau khi PASS, người nhận gửi `recipient-smoke.json` và xác nhận trên PR bàn giao.
'''), code('''RECEIVER_NAME = ""  # tên người thực sự chạy, ví dụ Khôi
DATASET_URL = "https://www.kaggle.com/datasets/minh3m25/alpr-train-dev-v1"
DATASET_VERSION = "1"  # phiên bản dataset đã xử lý, không phải CCPD2019 nguồn
BUNDLE_OVERRIDE = None  # thường giữ None để tự tìm trong /kaggle/input
'''), code('''from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, sys
import numpy as np

if not all(str(value).strip() for value in [RECEIVER_NAME, DATASET_URL, DATASET_VERSION]):
    raise ValueError("Điền tên người chạy, URL và phiên bản dataset train/dev trước.")
input_root = Path("/kaggle/input")
if any(input_root.rglob("test-samples.jsonl")):
    raise ValueError("Input đang chứa nhãn test; B/C chỉ gắn Dataset train/dev riêng.")
candidates = [p.parent for p in input_root.rglob("bundle-metadata.json")
              if (p.parent / "annotations/train-samples.jsonl").is_file()]
bundle = Path(BUNDLE_OVERRIDE) if BUNDLE_OVERRIDE else (candidates[0] if len(candidates) == 1 else None)
if bundle is None:
    raise RuntimeError(f"Cần đúng một bundle train/dev, tìm được {len(candidates)}; điền BUNDLE_OVERRIDE nếu cần.")
expected_split = "64144acff07c9a4bd55fb54d4bb6542258314416b4e9789897a09c5ba5d1d91b"
expected_charset = "f77e2ec87e92a0fa1b13495ae7c2b3ad5267387431c981c1110932e2bcb8c87d"
for name, expected in [("split-manifest.json", expected_split), ("charset.json", expected_charset)]:
    if hashlib.sha256((bundle / name).read_bytes()).hexdigest() != expected:
        raise ValueError(f"{name} khác release đã chốt.")
metadata = json.loads((bundle / "bundle-metadata.json").read_text(encoding="utf-8"))
if metadata["split_manifest_sha256"] != expected_split or metadata["charset_sha256"] != expected_charset or metadata["code_snapshot"] != "30ca9f5a5ddd":
    raise ValueError("Bundle metadata không khớp split/charset.")
code_manifest = json.loads((bundle / "consumer-code-manifest.json").read_text(encoding="utf-8"))
if code_manifest["code_snapshot"] != metadata["code_snapshot"]:
    raise ValueError("Consumer code snapshot không khớp.")
for item in code_manifest["files"]:
    target = (bundle / item["path"]).resolve()
    if not target.is_relative_to(bundle.resolve()) or hashlib.sha256(target.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError("Consumer code bị thiếu hoặc sai checksum.")
consumer_src = (bundle / "consumer-code/src").resolve()
sys.path.insert(0, str(consumer_src))
from alpr.data import loading, preprocessing
if not Path(loading.__file__).resolve().is_relative_to(consumer_src):
    raise RuntimeError("Module alpr cũ đang nằm trong RAM; dùng session mới cho notebook kiểm nhận.")
split = json.loads((bundle / "split-manifest.json").read_text(encoding="utf-8"))
summary = {}
for name, expected_N in [("train", 5000), ("dev", 500)]:
    rows = loading.read_samples(bundle, name)
    if len(rows) != expected_N or sorted(row["sample_id"] for row in rows) != split["members"][name]:
        raise ValueError("Số lượng hoặc ID khác split đã chốt.")
    crop_rows = [json.loads(line) for line in (bundle / f"annotations/{name}-crops.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    crops = {row["sample_id"]: row for row in crop_rows}
    if len(crops) != len(rows) or set(crops) != {row["sample_id"] for row in rows}:
        raise ValueError("Crop không phủ đủ ảnh.")
    tensors = []
    for sample in rows[:8]:
        pixels = loading.load_pixels(bundle, sample)
        label = loading.resolve_file(bundle, f"labels/{name}/{sample['sample_id']}.txt").read_text().split()
        x1, y1, x2, y2 = sample["annotation"]["bbox_xyxy"]
        expected = [(x1+x2)/2/sample["width_px"], (y1+y2)/2/sample["height_px"],
                    (x2-x1)/sample["width_px"], (y2-y1)/sample["height_px"]]
        if len(label) != 5 or label[0] != "0" or not np.allclose([float(v) for v in label[1:]], expected, atol=1e-9, rtol=0):
            raise ValueError("Nhãn YOLO sai.")
        crop = crops[sample["sample_id"]]
        crop_path = loading.resolve_file(bundle, crop["path"])
        if hashlib.sha256(crop_path.read_bytes()).hexdigest() != crop["sha256"]:
            raise ValueError("GT crop sai checksum.")
        tensors.append(preprocessing.preprocess_crop(preprocessing.crop_rgb(pixels, sample["annotation"]["bbox_xyxy"])))
    batch = np.stack(tensors)
    if batch.shape != (8, 1, 32, 160) or not np.isfinite(batch).all():
        raise ValueError("Batch OCR sai shape hoặc có NaN.")
    summary[name] = {"N":len(rows), "sampled_images":8, "ocr_numpy_batch_shape":list(batch.shape)}
receipt = {
    "status":"PASS", "checked_at":datetime.now(timezone.utc).isoformat(),
    "receiver_name_as_entered":RECEIVER_NAME, "dataset_url":DATASET_URL,
    "dataset_version_as_entered":DATASET_VERSION,
    "split_manifest_sha256":expected_split, "charset_sha256":expected_charset,
    "code_snapshot":metadata["code_snapshot"], "sample_loading":summary,
    "scope":"Split/charset/code pin, sample image+YOLO loading and OCR NumPy batches; no model training.",
    "G1_signoff":"PENDING: người nhận xác nhận trên PR, không tự ký bằng notebook."
}
output = Path("/kaggle/working/recipient-smoke.json")
output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+"\\n", encoding="utf-8")
print(json.dumps(receipt, ensure_ascii=False, indent=2))
print("Biên bản:", output)
'''), md('''Sau khi PASS, gửi file `recipient-smoke.json` vào PR bàn giao và xác nhận tên/version đã dùng.
A cập nhật trạng thái nhận bàn giao sau khi kiểm bằng chứng. Giữ nguyên split và charset khi train.
B dùng images/labels; C dùng crops và annotations/*-crops.jsonl cùng consumer-code preprocessing.
''')]
    for index, cell in enumerate(cells):
        cell['id'] = f'bc-receipt-{index}'
    notebook = {'cells':cells, 'nbformat':4, 'nbformat_minor':5,
                'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
                            'language_info':{'name':'python'},'alpr_notebook_version':'BC-RECEIPT-1.0'}}
    target = ROOT / 'notebooks/BC_receive_data.ipynb'
    target.write_bytes((json.dumps(notebook, ensure_ascii=False, indent=2)+'\n').encode('utf-8'))
    print(target)


if __name__ == '__main__':
    build()
