"""B (week 2) driver: make-yaml, train, evaluate, export-crops, manifest.

Run from the repo root, e.g. on Kaggle after `git clone`:
  python -X utf8 scripts/b_detector.py make-yaml --bundle <bundle_root> --out work/data.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from alpr.data.loading import load_pixels, read_samples  # noqa: E402
from alpr.data.preprocessing import crop_rgb, pixel_sha256  # noqa: E402
from alpr.detection.detector import RUNTIME_CONF, YoloDetector, file_sha256, select_top1  # noqa: E402
from alpr.evaluation.detection import evaluate_detection  # noqa: E402
from alpr.interfaces import RuntimeImage  # noqa: E402


def find_bundle(root: Path) -> Path:
    hits = [p.parent for p in root.rglob('bundle-metadata.json')]
    if len(hits) != 1:
        raise SystemExit(f'expected exactly 1 bundle under {root}, found {len(hits)}: {hits}')
    return hits[0]


def cmd_make_yaml(args) -> None:
    bundle = Path(args.bundle).resolve()
    if args.bundle == 'auto':
        bundle = find_bundle(Path('/kaggle/input'))
    text = (f"path: {bundle.as_posix()}\ntrain: images/train\nval: images/dev\n"
            "names:\n  0: plate\n")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding='utf-8')
    print(f'bundle root: {bundle}\nwrote {out}\n{text}')


def cmd_train(args) -> None:
    from ultralytics import YOLO, settings
    # Kaggle có sẵn wandb/ray/...; callback tích hợp của Ultralytics 8.3.0 không tương thích và làm train lỗi.
    settings.update({k: False for k in ('wandb', 'raytune', 'clearml', 'comet', 'dvc',
                                        'mlflow', 'neptune', 'tensorboard', 'hub')})
    model = YOLO(args.weights)  # COCO-pretrained init only (source/license recorded in manifest)
    model.train(data=args.data, imgsz=640, epochs=args.epochs, batch=args.batch, patience=5, seed=42,
                deterministic=True, fliplr=0.0, flipud=0.0, project=args.project, name=args.name,
                device=args.device, workers=2, exist_ok=True, plots=False, fraction=args.fraction)
    print('best checkpoint:', Path(args.project) / args.name / 'weights' / 'best.pt')


def dev_samples(bundle: Path):
    return read_samples(bundle, 'dev')


def cmd_evaluate(args) -> None:
    bundle = Path(args.bundle)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    detector = YoloDetector(args.checkpoint, device=args.device)
    samples = dev_samples(bundle)
    preds, gt, per_image = [], {}, []
    for sample in samples:
        pixels = load_pixels(bundle, sample, verify=False)
        dets = detector.detect(RuntimeImage(sample['sample_id'], pixels))
        preds.extend(dets)
        gt[sample['sample_id']] = [float(v) for v in sample['annotation']['bbox_xyxy']]
        top = select_top1(dets, args.conf)
        per_image.append({'sample_id': sample['sample_id'], 'n_candidates': len(dets),
                          'top1_score': None if top is None else top['score'],
                          'top1_bbox': None if top is None else top['bbox_xyxy']})
    (out / 'dev-detections.jsonl').write_text(
        ''.join(json.dumps(p, ensure_ascii=False) + '\n' for p in preds), encoding='utf-8')
    metrics = evaluate_detection(preds, gt, conf=args.conf)
    metrics['detector_checkpoint_sha256'] = detector.checkpoint_sha256
    (out / 'dev-detection-metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    with open(out / 'dev-per-image.csv', 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_image[0]))
        writer.writeheader()
        writer.writerows(per_image)
    print(json.dumps(metrics, indent=2))
    thresholds = {'precision': 0.8, 'recall': 0.85, 'mAP50': 0.8, 'mAP50_95': 0.5}
    for key, minimum in thresholds.items():
        print(f'{key}: {metrics[key]:.4f} (min {minimum}) -> {"PASS" if metrics[key] >= minimum else "FAIL"}')


def cmd_export_crops(args) -> None:
    from PIL import Image
    bundle = Path(args.bundle)
    out = Path(args.out)
    crop_dir = out / 'predicted-dev-crops'
    crop_dir.mkdir(parents=True, exist_ok=True)
    detector = YoloDetector(args.checkpoint, device=args.device)
    rows, no_det, crop_err = [], 0, 0
    samples = dev_samples(bundle)
    for sample in samples:
        pixels = load_pixels(bundle, sample, verify=False)
        top = select_top1(detector.detect(RuntimeImage(sample['sample_id'], pixels)), args.conf)
        if top is None:
            no_det += 1
            continue
        try:
            crop = crop_rgb(pixels, top['bbox_xyxy'])  # rectangle, padding 0
        except ValueError:
            crop_err += 1
            continue
        crop_id = f"{sample['sample_id']}:pred0"
        rel = f"predicted-dev-crops/{sample['sample_id']}.png"
        Image.fromarray(crop).save(out / rel)
        rows.append({'crop_id': crop_id, 'sample_id': sample['sample_id'], 'image_id': sample['image_id'],
                     'split': 'dev', 'crop_kind': 'pred_bbox', 'path': rel,
                     'sha256': file_sha256(out / rel), 'bbox_xyxy': top['bbox_xyxy'],
                     'score': top['score'], 'parent_image_sha256': sample['image_sha256'],
                     'preprocess_version': 'gray32x160-bilinear-pad127-v1',
                     'detector_checkpoint_sha256': detector.checkpoint_sha256, 'plate_text_nfc': None})
    (out / 'predicted-dev-crops.jsonl').write_text(
        ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    summary = {'N_dev': len(samples), 'N_crops': len(rows), 'N_no_detection_or_low_conf': no_det,
               'N_crop_error': crop_err, 'conf': args.conf,
               'coverage': len(rows) / len(samples) if samples else None}
    (out / 'predicted-dev-crops-summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


def cmd_manifest(args) -> None:
    ckpt = Path(args.checkpoint)
    record = {'contract_version': 'alpr-contract-v1', 'manifest_version': 'alpr-manifest-v1',
              'status': 'READY', 'model_kind': 'detector', 'architecture': 'yolov8n',
              'framework_version': args.ultralytics_version, 'checkpoint_sha256': file_sha256(ckpt),
              'checkpoint_size_bytes': ckpt.stat().st_size, 'pretrained_init': args.weights,
              'seed': 42, 'imgsz': 640, 'runtime_conf': RUNTIME_CONF, 'nms_iou': 0.5}
    Path(args.out).write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps(record, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('make-yaml')
    a.add_argument('--bundle', default='auto', help="bundle root, or 'auto' to search /kaggle/input")
    a.add_argument('--out', default='work/data.yaml')
    t = sub.add_parser('train')
    t.add_argument('--data', default='work/data.yaml')
    t.add_argument('--weights', default='yolov8n.pt')
    t.add_argument('--epochs', type=int, default=30)
    t.add_argument('--batch', type=int, default=16)
    t.add_argument('--fraction', type=float, default=1.0, help='fraction of train set (pilot uses 0.2)')
    t.add_argument('--project', default='work/runs')
    t.add_argument('--name', default='b-detector')
    t.add_argument('--device', default='0')
    for name in ('evaluate', 'export-crops'):
        e = sub.add_parser(name)
        e.add_argument('--bundle', required=True)
        e.add_argument('--checkpoint', required=True)
        e.add_argument('--out', default='work/out')
        e.add_argument('--conf', type=float, default=RUNTIME_CONF)
        e.add_argument('--device', default=None)
    m = sub.add_parser('manifest')
    m.add_argument('--checkpoint', required=True)
    m.add_argument('--out', default='work/out/detector-model-manifest.json')
    m.add_argument('--weights', default='yolov8n.pt')
    m.add_argument('--ultralytics-version', default='8.3.0')
    args = p.parse_args()
    {'make-yaml': cmd_make_yaml, 'train': cmd_train, 'evaluate': cmd_evaluate,
     'export-crops': cmd_export_crops, 'manifest': cmd_manifest}[args.cmd](args)


if __name__ == '__main__':
    main()
