"""B (week 2) driver: make-yaml, train, evaluate, export-crops, manifest.

Run from the repo root, e.g. on Kaggle after `git clone`:
  python -X utf8 scripts/b_detector.py make-yaml --bundle auto --out work/data.yaml

evaluate/export-crops/manifest verify the checkpoint SHA256 against configs/detector-v1.json BEFORE loading it
(--expected-sha256 may only restate the config hash; a different value is rejected), and require the dev IDs to
match the pinned split manifest.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))

from alpr.detection.contract import artifact_record, build_model_manifest, validate_record  # noqa: E402
from alpr.detection.detector import RUNTIME_CONF, YoloDetector, file_sha256  # noqa: E402
from alpr.detection.runner import run_evaluate, run_export_crops  # noqa: E402

DEFAULT_CONFIG = REPO / 'configs' / 'detector-v1.json'
EVIDENCE_FILES = ('dev-detection-metrics.json', 'dev-detections.jsonl', 'dev-per-image.csv',
                  'predicted-dev-crops.jsonl', 'predicted-dev-top1-detections.jsonl',
                  'predicted-dev-crops-summary.json')


def find_bundle(root: Path) -> Path:
    hits = [p.parent for p in root.rglob('bundle-metadata.json')]
    if len(hits) != 1:
        raise SystemExit(f'expected exactly 1 bundle under {root}, found {len(hits)}: {hits}')
    return hits[0]


def load_config(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def resolve_expected_sha256(override: str | None, config: dict) -> str:
    """The checkpoint hash comes from the packaged config. --expected-sha256 may only restate it: a different
    value would let a manifest/result be tied to a hash that the shipped config does not pin."""
    pinned = config['detector_checkpoint_sha256']
    if override and override.lower() != pinned.lower():
        raise SystemExit(f'--expected-sha256 {override} differs from detector_checkpoint_sha256 {pinned} in the '
                         'config; change the config (and re-release) instead of overriding the hash')
    return pinned


def make_detector(args, config: dict) -> YoloDetector:
    expected = resolve_expected_sha256(args.expected_sha256, config)
    return YoloDetector(args.checkpoint, expected_sha256=expected, device=args.device)


def cmd_make_yaml(args) -> None:
    bundle = find_bundle(Path('/kaggle/input')) if args.bundle == 'auto' else Path(args.bundle).resolve()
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
    model = YOLO(args.weights)  # COCO-pretrained init only (source/license recorded in the config)
    model.train(data=args.data, imgsz=640, epochs=args.epochs, batch=args.batch, patience=5, seed=42,
                deterministic=True, fliplr=0.0, flipud=0.0, project=args.project, name=args.name,
                device=args.device, workers=2, exist_ok=True, plots=False, fraction=args.fraction)
    print('best checkpoint:', Path(args.project) / args.name / 'weights' / 'best.pt')


def cmd_evaluate(args) -> None:
    config = load_config(args.config)
    detector = make_detector(args, config)
    metrics = run_evaluate(Path(args.bundle), Path(args.out), detector, args.conf,
                           config['data']['split_manifest_sha256'])
    print(json.dumps(metrics, indent=2))
    thresholds = {'precision': 0.8, 'recall': 0.85, 'mAP50': 0.8, 'mAP50_95': 0.5}
    for key, minimum in thresholds.items():
        print(f'{key}: {metrics[key]:.4f} (min {minimum}) -> {"PASS" if metrics[key] >= minimum else "FAIL"}')


def cmd_export_crops(args) -> None:
    config = load_config(args.config)
    detector = make_detector(args, config)
    summary = run_export_crops(Path(args.bundle), Path(args.out), detector, args.conf,
                               config['data']['split_manifest_sha256'])
    print(json.dumps(summary, indent=2))


def cmd_manifest(args) -> None:
    """Write detector-model-manifest.json (ModelManifest, READY). Needs the config, the split manifest and
    data manifest bytes; refuses to write if the contract validation fails."""
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config_path = Path(args.config)
    config = load_config(config_path)
    expected = resolve_expected_sha256(args.expected_sha256, config)
    ckpt_hash = file_sha256(args.checkpoint)
    if ckpt_hash != expected:
        raise SystemExit(f'checkpoint sha256 mismatch: expected {expected}, got {ckpt_hash}')
    target = out / 'best.pt'
    if not target.exists():
        shutil.copy2(args.checkpoint, target)
    if file_sha256(target) != expected:
        raise SystemExit('best.pt in the output directory does not match the expected hash')

    split_hash = file_sha256(args.split_manifest)
    if split_hash != config['data']['split_manifest_sha256']:
        raise SystemExit(f'split manifest hash {split_hash} != config {config["data"]["split_manifest_sha256"]}')
    data_manifest = json.loads(Path(args.data_manifest).read_text(encoding='utf-8'))
    if data_manifest.get('split_manifest_sha256') != split_hash:
        raise SystemExit('data manifest does not reference this split manifest')

    shutil.copy2(config_path, out / 'detector-v1.json')
    artifacts = [artifact_record(out, 'best.pt', 'checkpoint'), artifact_record(out, 'detector-v1.json', 'runtime')]
    artifacts += [artifact_record(out, name, 'evidence') for name in EVIDENCE_FILES if (out / name).is_file()]
    try:  # installed package version, read from metadata (no heavy import of ultralytics/cv2)
        from importlib.metadata import PackageNotFoundError, version
        framework = version('ultralytics')
    except PackageNotFoundError:
        framework = config['framework']['ultralytics']
    manifest = build_model_manifest(
        checkpoint_sha256=ckpt_hash, framework_version=framework, config_sha256=file_sha256(config_path),
        data_manifest_sha256=file_sha256(args.data_manifest), split_manifest_sha256=split_hash, artifacts=artifacts)
    validate_record('ModelManifest', manifest)
    path = out / 'detector-model-manifest.json'
    path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(manifest, indent=2))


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
        e.add_argument('--config', default=str(DEFAULT_CONFIG))
        e.add_argument('--expected-sha256', default=None,
                       help='optional assertion: must equal detector_checkpoint_sha256 in the config')
    m = sub.add_parser('manifest')
    m.add_argument('--checkpoint', required=True)
    m.add_argument('--bundle', required=True, help='bundle root: split-manifest.json is read from here')
    m.add_argument('--data-manifest', required=True, help='data-manifest.json of the released data version')
    m.add_argument('--out-dir', default='work/out')
    m.add_argument('--config', default=str(DEFAULT_CONFIG))
    m.add_argument('--expected-sha256', default=None,
                   help='optional assertion: must equal detector_checkpoint_sha256 in the config')
    args = p.parse_args()
    if args.cmd == 'manifest':
        args.split_manifest = str(Path(args.bundle) / 'split-manifest.json')
    {'make-yaml': cmd_make_yaml, 'train': cmd_train, 'evaluate': cmd_evaluate,
     'export-crops': cmd_export_crops, 'manifest': cmd_manifest}[args.cmd](args)


if __name__ == '__main__':
    main()
