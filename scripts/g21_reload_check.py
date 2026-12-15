"""G2.1: reload the detector in a fresh process with the network blocked and re-run 20 dev images.

The 20 detections are compared with the reference run (dev-detections.jsonl from `b_detector.py evaluate`).
PASS = checkpoint hash/head verified on reload, no network used, AT LEAST `--min-images` (20) images were really
checked, and every checked image gives the same detections (count, bbox within 0.5 px, score within 1e-3) as the
reference run. `--n` below the minimum is refused (it can no longer produce a PASS on an empty/short sample).
Only the dev split is read; test is never touched.
"""
import argparse
import json
import os
import socket
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))


def block_network() -> None:
    """Make any network use raise, so a pass proves the reload needs no internet."""
    def refuse(*_a, **_k):
        raise OSError('network blocked by g21_reload_check')
    socket.socket.connect = refuse
    socket.socket.connect_ex = refuse
    socket.create_connection = refuse
    socket.getaddrinfo = refuse
    for key in ('YOLO_OFFLINE', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        os.environ[key] = '1'


MIN_IMAGES = 20


def gate_passes(n_checked: int, all_images_ok: bool, network_blocked: bool, min_images: int = MIN_IMAGES) -> bool:
    """G2.1 verdict. Never PASS on fewer than `min_images` really-checked images or with the network reachable."""
    return bool(n_checked >= min_images and all_images_ok and network_blocked)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--reference', required=True, help='dev-detections.jsonl of the evaluate run')
    parser.add_argument('--config', default=str(REPO / 'configs' / 'detector-v1.json'))
    parser.add_argument('--n', type=int, default=MIN_IMAGES)
    parser.add_argument('--min-images', type=int, default=MIN_IMAGES)
    parser.add_argument('--out', default='g21-reload-log.json')
    args = parser.parse_args()
    if args.min_images < MIN_IMAGES:
        parser.error(f'--min-images must be >= {MIN_IMAGES} (G2.1 is defined on 20 dev images)')
    if args.n < args.min_images:
        parser.error(f'--n {args.n} is below --min-images {args.min_images}: G2.1 needs at least '
                     f'{args.min_images} images')

    block_network()
    network_blocked = False
    try:
        socket.create_connection(('1.1.1.1', 53), timeout=2)
    except OSError:
        network_blocked = True

    from alpr.data.loading import load_pixels
    from alpr.detection.dataset import read_pinned_samples
    from alpr.detection.detector import YoloDetector
    from alpr.interfaces import RuntimeImage

    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    expected = config['detector_checkpoint_sha256']
    split_sha = config['data']['split_manifest_sha256']
    bundle = Path(args.bundle)

    detector = YoloDetector(args.checkpoint, expected_sha256=expected)  # hash + task + class check happen here
    samples = read_pinned_samples(bundle, 'dev', split_sha)[:args.n]

    reference: dict[str, list[dict]] = {}
    for line in Path(args.reference).read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        reference.setdefault(row['sample_id'], []).append(row)

    rows, ok_all = [], True
    for sample in samples:
        sid = sample['sample_id']
        dets = detector.detect(RuntimeImage(sid, load_pixels(bundle, sample, verify=False)))
        ref = reference.get(sid, [])
        same_count = len(dets) == len(ref)
        max_box = max_score = 0.0
        if same_count:
            for new, old in zip(dets, ref):
                max_box = max(max_box, max(abs(a - b) for a, b in zip(new['bbox_xyxy'], old['bbox_xyxy'])))
                max_score = max(max_score, abs(new['score'] - old['score']))
        ok = same_count and max_box <= 0.5 and max_score <= 1e-3 and len(dets) > 0
        ok_all &= ok
        rows.append({'sample_id': sid, 'n_new': len(dets), 'n_ref': len(ref),
                     'max_bbox_diff_px': round(max_box, 6), 'max_score_diff': round(max_score, 8), 'ok': ok})

    passed = gate_passes(len(rows), ok_all, network_blocked, args.min_images)
    result = {'gate': 'G2.1', 'n_images': len(rows), 'min_images': args.min_images,
              'network_blocked': network_blocked,
              'checkpoint_sha256': detector.checkpoint_sha256, 'expected_sha256': expected,
              'split_manifest_sha256': split_sha, 'all_ok': passed, 'images': rows}
    Path(args.out).write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'images'}, indent=2))
    print(f"{sum(r['ok'] for r in rows)}/{len(rows)} images match the reference run (need >= {args.min_images})")
    print('G2.1', 'PASS' if passed else 'FAIL')
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
