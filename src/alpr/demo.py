"""Offline image/batch demo. Filenames are display metadata only."""
import csv
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from alpr.data.preprocessing import crop_rgb
from alpr.interfaces import RuntimeImage


def run_batch(paths, pipeline, output):
    paths = list(map(Path, paths))
    if not paths:
        raise ValueError("Supply at least one input image")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, path in enumerate(paths, 1):
        sid = f"image-{index:04d}"
        try:
            with Image.open(path) as source:
                pixels = np.asarray(source.convert("RGB"))
        except (OSError, ValueError) as exc:
            prediction = dict(contract_version="alpr-contract-v1", sample_id=sid, status="invalid_input",
                              selected_detection=None, ocr=None, text_nfc="", error_code=type(exc).__name__,
                              run_id=pipeline.run_id, latency_ms=0.)
            pixels = None
        else:
            prediction = pipeline.predict(RuntimeImage(sid, pixels))
        row = dict(input_index=index, input_name=path.name, prediction=prediction,
                   annotated_image=None, plate_crop=None)
        if pixels is not None:
            annotated = Image.fromarray(pixels)
            selected = prediction["selected_detection"]
            if selected is not None and prediction["status"] != "crop_error":
                bbox = selected["bbox_xyxy"]
                crop = f"{sid}-crop.png"
                Image.fromarray(crop_rgb(pixels, bbox)).save(output / crop)
                row["plate_crop"] = crop
                ImageDraw.Draw(annotated).rectangle(bbox, outline="#21e6a5", width=4)
            annotated.thumbnail((1000, 700))
            row["annotated_image"] = f"{sid}.png"
            annotated.save(output / row["annotated_image"])
        rows.append(row)
    (output / "predictions.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    with (output / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["input_index", "input_name", "sample_id", "status", "text", "bbox_xyxy",
                  "detection_score", "ocr_confidence", "error_code", "latency_ms"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            result = row["prediction"]
            selected, ocr = result["selected_detection"], result["ocr"]
            writer.writerow(dict(input_index=row["input_index"], input_name=row["input_name"],
                sample_id=result["sample_id"], status=result["status"], text=result["text_nfc"],
                bbox_xyxy=json.dumps(selected["bbox_xyxy"]) if selected else "",
                detection_score=selected["score"] if selected else "",
                ocr_confidence=ocr.get("confidence") if ocr else "", error_code=result["error_code"],
                latency_ms=result["latency_ms"]))
    write_gallery(rows, output)
    return rows


def write_gallery(rows, output):
    cards = []
    for row in rows:
        result = row["prediction"]
        selected, ocr = result["selected_detection"], result["ocr"]
        esc = lambda value: html.escape(str(value))
        image = f'<img class="scene" src="{row["annotated_image"]}" alt="Ảnh có khung biển số">' if row["annotated_image"] else ''
        crop = f'<img class="crop" src="{row["plate_crop"]}" alt="Vùng biển số">' if row["plate_crop"] else ''
        cards.append(f'''<article><header><span>{row["input_index"]:02d} / {esc(row["input_name"])}</span>
<b class="state {'' if result["status"] == 'ok' else 'warning'}">{esc(result["status"])}</b></header>{image}<div class="details">{crop}
<h2>{esc(result["text_nfc"]) or '—'}</h2><p>Bbox: {esc([round(v, 1) for v in selected["bbox_xyxy"]] if selected else '—')}</p>
<p>Detection score: {esc(round(selected["score"], 4) if selected else '—')} · OCR confidence:
{esc(round(ocr["confidence"], 4) if ocr and ocr.get("confidence") is not None else '—')}</p>
<p>{result["latency_ms"]:.1f} ms · Lỗi: {esc(result["error_code"] or '—')}</p></div></article>''')
    document = '''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>ALPR · Kết quả demo</title><style>
*{box-sizing:border-box}body{margin:0;background:#101820;color:#eaf0f5;font:16px Segoe UI,Arial,sans-serif}
main{max-width:1180px;margin:auto;padding:42px 24px}h1{font-size:36px;margin:8px 0}p{color:#b3c3d0;line-height:1.6}
.kicker{color:#21e6a5;letter-spacing:3px;font-size:12px}nav{margin:24px 0}a{color:#21e6a5;margin-right:24px}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:24px}
article{background:#1b2833;border:1px solid #354653;border-radius:12px;overflow:hidden}header{padding:16px;display:flex;gap:12px;justify-content:space-between;overflow-wrap:anywhere}
.state{color:#21e6a5}.state.warning{color:#ffbd78}.scene{width:100%;height:290px;object-fit:contain;background:#080f14}.details{padding:20px;overflow-wrap:anywhere}
.crop{max-width:100%;height:72px;object-fit:contain}h2{font-size:34px;margin:16px 0}.details p{font-size:13px;margin:8px 0}
</style><main><div class="kicker">ALPR / OFFLINE DEMO</div><h1>Đọc biển số từ ảnh</h1>
<p>Mỗi đầu vào có một kết quả, kể cả ảnh lỗi. Điểm tin cậy là điểm của mô hình, không phải xác suất đọc đúng.</p>
<nav><a href="predictions.csv">Tải CSV</a><a href="predictions.json">Xem JSON</a></nav><section>'''
    (output / "index.html").write_text(document + "\n".join(cards) + "</section></main></html>", encoding="utf8")
