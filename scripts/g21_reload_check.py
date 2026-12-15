"""G2.1: reload the detector in a fresh process with the network blocked and re-run 20 dev images.

The 20 detections are compared with the reference run (dev-detections.jsonl from `b_detector.py evaluate`).
PASS = checkpoint hash/head verified on reload, no network used, and every one of the 20 images gives the
same detections (count, bbox within 0.5 px, score within 1e-3) as the reference run.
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--reference', required=True, help='dev-detections.jsonl of the evaluate run')
    parser.add_argument('--config', default=str(REPO / 'configs' / 'detector-v1.json'))
    parser.add_argument('--n', type=int, default=20)
    parser.add_argument('--out', default='g21-reload-log.json')
    args = parser.parse_args()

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

    result = {'gate': 'G2.1', 'n_images': len(rows), 'network_blocked': network_blocked,
              'checkpoint_sha256': detector.checkpoint_sha256, 'expected_sha256': expected,
              'split_manifest_sha256': split_sha, 'all_ok': bool(ok_all and network_blocked),
              'images': rows}
    Path(args.out).write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'images'}, indent=2))
    print(f"{sum(r['ok'] for r in rows)}/{len(rows)} images match the reference run")
    print('G2.1', 'PASS' if result['all_ok'] else 'FAIL')
    return 0 if result['all_ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
