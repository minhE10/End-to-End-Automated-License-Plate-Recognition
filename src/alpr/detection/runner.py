"""Dev evaluation and predicted-crop export for the detector (owner: B).

Both functions take an already-constructed detector (anything with .detect() and .checkpoint_sha256),
so they are testable without Ultralytics. Samples come from read_pinned_samples(): missing/extra/duplicate
dev IDs are rejected before any metric or coverage is reported.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image

from ..data.loading import load_pixels
from ..data.preprocessing import crop_rgb
from ..evaluation.detection import evaluate_detection
from ..interfaces import RuntimeImage
from .contract import CROP_PREPROCESS_VERSION, validate_records
from .dataset import read_pinned_samples
from .detector import RUNTIME_CONF, file_sha256, select_top1


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


def run_evaluate(bundle: Path, out: Path, detector, conf: float = RUNTIME_CONF,
                 split_manifest_sha256: str | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    samples = read_pinned_samples(bundle, 'dev', split_manifest_sha256)
    preds, gt, per_image = [], {}, []
    for sample in samples:
        pixels = load_pixels(bundle, sample, verify=False)
        dets = detector.detect(RuntimeImage(sample['sample_id'], pixels))
        preds.extend(dets)
        gt[sample['sample_id']] = [float(v) for v in sample['annotation']['bbox_xyxy']]
        top = select_top1(dets, conf)
        per_image.append({'sample_id': sample['sample_id'], 'n_candidates': len(dets),
                          'top1_score': None if top is None else top['score'],
                          'top1_bbox': None if top is None else top['bbox_xyxy']})
    validate_records('DetectionPrediction', preds)
    _write_jsonl(out / 'dev-detections.jsonl', preds)
    metrics = evaluate_detection(preds, gt, conf=conf)
    metrics['detector_checkpoint_sha256'] = detector.checkpoint_sha256
    (out / 'dev-detection-metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    with open(out / 'dev-per-image.csv', 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_image[0]))
        writer.writeheader()
        writer.writerows(per_image)
    return metrics


def run_export_crops(bundle: Path, out: Path, detector, conf: float = RUNTIME_CONF,
                     split_manifest_sha256: str | None = None) -> dict:
    """Export top-1 predicted dev crops. Crop rows follow OCRCrop exactly (no extra fields);
    the selected detections (with score) go to predicted-dev-top1-detections.jsonl as DetectionPrediction.
    Link: crop_id '<sample_id>:pred0' <-> detection_id '<sample_id>:d0' (top-1 is always rank 0)."""
    crop_dir = out / 'predicted-dev-crops'
    crop_dir.mkdir(parents=True, exist_ok=True)
    samples = read_pinned_samples(bundle, 'dev', split_manifest_sha256)
    crops, detections, no_det, crop_err = [], [], 0, 0
    for sample in samples:
        pixels = load_pixels(bundle, sample, verify=False)
        top = select_top1(detector.detect(RuntimeImage(sample['sample_id'], pixels)), conf)
        if top is None:
            no_det += 1
            continue
        try:
            crop = crop_rgb(pixels, top['bbox_xyxy'])  # rectangle, padding 0
        except ValueError:
            crop_err += 1
            continue
        rel = f"predicted-dev-crops/{sample['sample_id']}.png"
        Image.fromarray(crop).save(out / rel)
        crops.append({'crop_id': f"{sample['sample_id']}:pred0", 'sample_id': sample['sample_id'],
                      'image_id': sample['image_id'], 'split': 'dev', 'crop_kind': 'pred_bbox', 'path': rel,
                      'sha256': file_sha256(out / rel), 'bbox_xyxy': top['bbox_xyxy'],
                      'parent_image_sha256': sample['image_sha256'],
                      'preprocess_version': CROP_PREPROCESS_VERSION,
                      'detector_checkpoint_sha256': detector.checkpoint_sha256, 'plate_text_nfc': None})
        detections.append(dict(top))
    validate_records('OCRCrop', crops)
    validate_records('DetectionPrediction', detections)
    _write_jsonl(out / 'predicted-dev-crops.jsonl', crops)
    _write_jsonl(out / 'predicted-dev-top1-detections.jsonl', detections)
    summary = {'N_dev': len(samples), 'N_crops': len(crops), 'N_no_detection_or_low_conf': no_det,
               'N_crop_error': crop_err, 'conf': conf,
               'coverage': len(crops) / len(samples) if samples else None}
    (out / 'predicted-dev-crops-summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary
