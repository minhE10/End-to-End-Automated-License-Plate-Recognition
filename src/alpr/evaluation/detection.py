"""Detection evaluator: precision/recall at fixed conf, AP50 and AP50:95 (one class, one GT per image).

Pure Python/numpy. GT is evaluator-only. Every GT image counts in the denominator, even with no prediction.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .metrics import iou

IOU_THRESHOLDS = [round(0.5 + 0.05 * i, 2) for i in range(10)]
AP_MIN_SCORE = 0.001
MAX_DET = 100


def _match(preds: list[dict], gt: Mapping[str, list[float]], threshold: float) -> list[bool]:
    """Greedy 1:1 match in descending score order; returns TP flag per prediction (same order)."""
    used: set[str] = set()
    flags = []
    for pred in preds:
        gt_box = gt.get(pred['sample_id'])
        ok = gt_box is not None and pred['sample_id'] not in used and iou(pred['bbox_xyxy'], gt_box) >= threshold
        if ok:
            used.add(pred['sample_id'])
        flags.append(ok)
    return flags


def _sorted(preds: Sequence[dict]) -> list[dict]:
    return sorted(preds, key=lambda p: (-p['score'], p['sample_id'], *p['bbox_xyxy']))


def average_precision(preds: list[dict], gt: Mapping[str, list[float]], threshold: float) -> float:
    flags = _match(preds, gt, threshold)
    n_gt = len(gt)
    if n_gt == 0:
        raise ValueError('no ground truth')
    tp = np.cumsum(flags).astype(np.float64)
    fp = np.cumsum([not f for f in flags]).astype(np.float64)
    recall = tp / n_gt if len(flags) else np.array([])
    precision = tp / np.maximum(tp + fp, 1e-12) if len(flags) else np.array([])
    if len(flags) == 0:
        return 0.0
    # COCO-style: precision envelope (no sentinel points), then 101-point interpolation.
    precision = np.flip(np.maximum.accumulate(np.flip(precision)))
    grid = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, grid, side='left')
    values = [precision[i] if i < len(precision) else 0.0 for i in idx]
    return float(np.mean(values))


def evaluate_detection(predictions: Sequence[Mapping], ground_truth: Mapping[str, list[float]],
                       conf: float = 0.25) -> dict:
    """predictions: detection records (sample_id, bbox_xyxy, score). ground_truth: sample_id -> bbox_xyxy."""
    unknown = {p['sample_id'] for p in predictions} - set(ground_truth)
    if unknown:
        raise ValueError(f'predictions for unknown sample_ids: {sorted(unknown)[:3]}...')
    n_gt = len(ground_truth)
    if n_gt == 0:
        return {'N_images': 0, 'evaluation_error': 'empty_denominator'}
    # per-image cap of 100, score >= 0.001 for AP
    by_image: dict[str, list[dict]] = {}
    for p in predictions:
        if p['score'] >= AP_MIN_SCORE:
            by_image.setdefault(p['sample_id'], []).append(dict(p))
    ap_preds = []
    for items in by_image.values():
        ap_preds.extend(_sorted(items)[:MAX_DET])
    ap_preds = _sorted(ap_preds)

    ap_by_iou = {t: average_precision(ap_preds, ground_truth, t) for t in IOU_THRESHOLDS}

    pr_preds = _sorted([p for p in ap_preds if p['score'] >= conf])
    flags = _match(pr_preds, ground_truth, 0.5)
    tp = int(sum(flags))
    fp = len(flags) - tp
    fn = n_gt - tp
    return {
        'N_images': n_gt, 'conf': conf, 'iou_match': 0.5,
        'TP': tp, 'FP': fp, 'FN': fn, 'n_predictions': len(pr_preds),
        'precision': tp / (tp + fp) if (tp + fp) else 0.0,
        'no_predictions': (tp + fp) == 0,
        'recall': tp / n_gt,
        'mAP50': ap_by_iou[0.5],
        'mAP50_95': float(np.mean(list(ap_by_iou.values()))),
        'ap_by_iou': {str(k): v for k, v in ap_by_iou.items()},
        'evaluator_version': 'alpr-det-eval-v1',
    }
