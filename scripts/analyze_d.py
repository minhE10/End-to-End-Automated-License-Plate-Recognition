"""Derive strata, per-image CSV, edit taxonomy and private error galleries from frozen test predictions."""
import argparse
from collections import Counter
import csv
import html
import json
from pathlib import Path
import sys
import unicodedata


def alignment(prediction, truth):
    """Deterministic Levenshtein traceback, truth -> prediction, including character positions."""
    prediction, truth = map(lambda value: unicodedata.normalize("NFC", value), (prediction, truth))
    dp = [[0] * (len(prediction) + 1) for _ in range(len(truth) + 1)]
    for i in range(len(truth) + 1):
        dp[i][0] = i
    for j in range(len(prediction) + 1):
        dp[0][j] = j
    for i in range(1, len(truth) + 1):
        for j in range(1, len(prediction) + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1,
                           dp[i - 1][j - 1] + (truth[i - 1] != prediction[j - 1]))
    operations, i, j = [], len(truth), len(prediction)
    while i or j:
        if i and j and dp[i][j] == dp[i - 1][j - 1] + (truth[i - 1] != prediction[j - 1]):
            if truth[i - 1] != prediction[j - 1]:
                operations.append(dict(kind="substitution", position=i, truth=truth[i - 1], predicted=prediction[j - 1]))
            i, j = i - 1, j - 1
        elif i and dp[i][j] == dp[i - 1][j] + 1:
            operations.append(dict(kind="deletion", position=i, truth=truth[i - 1], predicted=""))
            i -= 1
        else:
            operations.append(dict(kind="insertion", position=i + 1, truth="", predicted=prediction[j - 1]))
            j -= 1
    return list(reversed(operations))


def write_csv(path, rows, fields=None):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=repo / "reports/runs/test-eval-v1/evaluation")
    parser.add_argument("--bundle", type=Path, default=repo / "data/raw/alpr-test-v1")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    sys.path.insert(0, str(repo / "src"))
    from PIL import Image, ImageDraw, ImageFont
    from alpr.data.loading import read_samples, load_pixels
    from alpr.data.preprocessing import crop_rgb
    from alpr.evaluation.metrics import text_metrics
    from alpr.evaluation.bundle import sha256
    from alpr.evaluation.pipeline import wilson95
    rows = [json.loads(line) for line in (args.evaluation / "predictions.jsonl").read_text(encoding="utf8").splitlines()]
    samples = {s["sample_id"]: s for s in read_samples(args.bundle, "test")}
    if len(rows) != 500 or len({r["sample_id"] for r in rows}) != 500 or {r["sample_id"] for r in rows} != set(samples):
        raise ValueError("Test prediction coverage mismatch")
    manifest = json.loads((args.evaluation / "run-manifest.json").read_text(encoding="utf8"))
    if sha256((args.evaluation / "predictions.jsonl").read_bytes()) != manifest["predictions_sha256"]:
        raise ValueError("Predictions changed since final test")
    metadata = {r["sample_id"]: r for r in json.loads((args.bundle / "test-source-metadata.json").read_text(encoding="utf8"))}
    definitions = dict(
        area_fraction=["<0.02", "0.02–0.04", ">=0.04", "unknown"],
        tilt_deviation_degrees=["<10", "10–20", ">=20", "unknown"],
        raw_brightness=["<80", "80–160", ">=160", "unknown"],
        raw_blur=["<50", "50–100", ">=100", "unknown"])
    groups = {key: {label: [] for label in labels} for key, labels in definitions.items()}
    groups["province"] = {}
    groups["subset"] = {}
    per_image, errors, operations_all = [], [], Counter()
    for row in rows:
        sid = row["sample_id"]
        sample, meta = samples[sid], metadata.get(sid, {})
        truth, predicted = row["ground_truth"]["plate_text_nfc"], row["pipeline_scored_text"]
        box = sample["annotation"]["bbox_xyxy"]
        area = (box[2] - box[0]) * (box[3] - box[1]) / (sample["width_px"] * sample["height_px"])
        try:
            tilt = max(abs(float(value) - 90) for value in meta["raw_tilt"].split("_"))
            brightness, blur = float(meta["raw_brightness"]), float(meta["raw_blur"])
        except (ValueError, KeyError):
            tilt = brightness = blur = None
        bucket = lambda value, lo, hi, labels: "unknown" if value is None else labels[0] if value < lo else labels[1] if value < hi else labels[2]
        tags = dict(area_fraction=bucket(area, .02, .04, definitions["area_fraction"]),
                    tilt_deviation_degrees=bucket(tilt, 10, 20, definitions["tilt_deviation_degrees"]),
                    raw_brightness=bucket(brightness, 80, 160, definitions["raw_brightness"]),
                    raw_blur=bucket(blur, 50, 100, definitions["raw_blur"]),
                    province=truth[0], subset=sample["subset"])
        for key, label in tags.items():
            groups[key].setdefault(label, []).append((predicted, truth))
        per_image.append(dict(sample_id=sid, ground_truth=truth, prediction=predicted, exact=row["exact"],
                              edit_distance=row["edit_distance"], top1_iou=row["top1_iou"],
                              status=row["pipeline"]["status"], matched=row["matched"], **tags))
        if not row["exact"]:
            ops = alignment(predicted, truth)
            if len(ops) != row["edit_distance"]:
                raise ValueError("Edit traceback differs from frozen metric")
            counts = Counter(op["kind"] for op in ops)
            operations_all.update(counts)
            categories = list(counts)
            if any(op["position"] == 1 for op in ops):
                categories.append("province_character")
            if any(op["kind"] == "deletion" and op["position"] > 1 and truth[op["position"] - 1] == truth[op["position"] - 2] for op in ops):
                categories.append("repeated_character_deletion")
            if row["top1_iou"] < .5:
                categories.append("detection_mismatch")
            errors.append(dict(audit_index=len(errors) + 1, **per_image[-1], taxonomy=categories, operations=ops))
    strata = []
    for attribute, bins in groups.items():
        for label, pairs in bins.items():
            metric = text_metrics(pairs)
            strata.append(dict(attribute=attribute, group=label, **metric,
                               wilson95=wilson95(metric["exact"], metric["N"])))
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "per-image.csv", per_image)
    write_csv(args.output / "strata.csv", strata)
    (args.output / "strata.json").write_text(json.dumps(dict(
        binning="Fixed descriptive bins chosen after prior test exposure; no model/config selection",
        definitions=definitions, tilt_definition="max(abs(raw_tilt_horizontal-90),abs(raw_tilt_vertical-90))",
        area_definition="GT bbox area / original image area", strata=strata), ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    (args.output / "error-audit.json").write_text(json.dumps(dict(
        N_errors=len(errors), N_audited=len(errors), character_edits=dict(operations_all),
        taxonomy_definition="Deterministic character alignment and detector IoU, not inferred visual root causes",
        errors=errors), ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
    cards, sheets = [], []
    for index, error in enumerate(errors):
        sample = samples[error["sample_id"]]
        pixels = load_pixels(args.bundle, sample)
        row = next(r for r in rows if r["sample_id"] == error["sample_id"])
        crop = Image.fromarray(crop_rgb(pixels, sample["annotation"]["bbox_xyxy"]))
        crop.thumbnail((570, 130))
        card = Image.new("RGB", (640, 240), "#f1f5f9")
        draw = ImageDraw.Draw(card)
        draw.text((14, 8), f'{index + 1:02d} · {error["sample_id"][:8]} · IoU {error["top1_iou"]:.3f}', font=font, fill="#172b40")
        card.paste(crop, (14, 44))
        draw.text((14, 180), f'GT {error["ground_truth"]}   PRED {error["prediction"]}', font=font, fill="#172b40")
        draw.text((14, 209), ", ".join(error["taxonomy"]), font=font, fill="#a32926")
        card.save(args.output / f"error-{index + 1:02d}.png")
        if index % 12 == 0:
            sheets.append(Image.new("RGB", (1280, 1440), "white"))
        sheets[-1].paste(card, ((index % 2) * 640, ((index % 12) // 2) * 240))
        cards.append(f'<article><img src="error-{index+1:02d}.png" alt="GT and prediction"><p>{html.escape(error["sample_id"])}</p></article>')
    for index, sheet in enumerate(sheets, 1):
        sheet.save(args.output / f"contact-sheet-{index}.png")
    (args.output / "index.html").write_text('<!doctype html><html lang="vi"><meta charset="utf-8"><title>ALPR error audit</title><style>body{background:#101820;color:white;font-family:Arial;padding:24px}section{display:flex;flex-wrap:wrap;gap:20px}article{width:640px}img{width:100%}</style><h1>Kiểm tra toàn bộ lỗi test</h1><p>GT crop và chuỗi đối chiếu; chỉ dùng trong phạm vi đồ án. Taxonomy theo phép chỉnh sửa ký tự, không suy diễn nguyên nhân.</p><section>' + "\n".join(cards) + '</section></html>', encoding="utf8")
    print(json.dumps(dict(images=len(rows), errors=len(errors), strata=len(strata), character_edits=dict(operations_all)), indent=2))


if __name__ == "__main__":
    main()
