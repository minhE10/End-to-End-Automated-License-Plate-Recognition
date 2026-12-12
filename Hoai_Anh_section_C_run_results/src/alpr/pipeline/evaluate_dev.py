"""Evaluate the integrated pipeline on original dev images with detector B."""
import argparse
import importlib
import json
from collections import Counter
from pathlib import Path

from alpr.data.loading import load_pixels, read_samples
from alpr.evaluation.metrics import iou, text_metrics
from alpr.interfaces import RuntimeImage
from alpr.pipeline.predict import PlatePipeline
from alpr.recognition.inference import PlateRecognizer


def evaluate(bundle, pipeline):
    samples = read_samples(bundle, 'dev')
    declared = json.loads((bundle / 'split-manifest.json').read_text(encoding='utf8'))['members']['dev']
    if len(samples) != len(declared) or {s['sample_id'] for s in samples} != set(declared):
        raise ValueError('Incomplete dev coverage')
    rows = []
    matched = []
    for sample in samples:
        image = RuntimeImage(sample['sample_id'], load_pixels(bundle, sample))
        prediction = pipeline.predict(image)
        truth = sample['annotation']
        top = prediction['selected_detection']
        overlap = iou(top['bbox_xyxy'], truth['bbox_xyxy']) if top else 0.
        pair = (prediction['text_nfc'], truth['plate_text_nfc'])
        if overlap >= 0.50 and prediction['status'] in ('ok', 'ocr_empty', 'ocr_error'):
            matched.append(pair)
        rows.append(dict(**prediction, iou=overlap, truth=pair[1]))
    metrics = dict(pipeline_all=text_metrics((r['text_nfc'], r['truth']) for r in rows),
                   ocr_pred_matched=text_metrics(matched), status_counts=dict(Counter(r['status'] for r in rows)))
    return rows, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('run', type=Path, help='OCR training output directory')
    parser.add_argument('detector_factory', help='module:function, returning a configured detector B')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    module, factory = args.detector_factory.split(':')
    detector = getattr(importlib.import_module(module), factory)()
    recognizer = PlateRecognizer(args.run / 'best.pt', (args.run / 'best.sha256').read_text().strip())
    rows, metrics = evaluate(args.bundle, PlatePipeline(detector, recognizer, args.run.name))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'dev-predictions.json').write_text(json.dumps(rows, ensure_ascii=False), encoding='utf8')
    (args.output / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(metrics)


if __name__ == '__main__':
    main()

