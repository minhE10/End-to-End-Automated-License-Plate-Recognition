"""NFC-only character metrics and half-open IoU. No format correction."""
from __future__ import annotations

import math
import unicodedata
from collections.abc import Iterable


def edit_distance(prediction: str, ground_truth: str) -> int:
    prediction, ground_truth = (unicodedata.normalize('NFC', s) for s in (prediction, ground_truth))
    previous = list(range(len(ground_truth) + 1))
    for i, a in enumerate(prediction, start=1):
        current = [i]
        for j, b in enumerate(ground_truth, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def text_metrics(pairs: Iterable[tuple[str, str]]) -> dict:
    """Pairs are (prediction, ground_truth), including empty predictions/failures."""
    edits = characters = exact = count = 0
    for prediction, ground_truth in pairs:
        prediction, ground_truth = (unicodedata.normalize('NFC', s) for s in (prediction, ground_truth))
        edits += edit_distance(prediction, ground_truth)
        characters += len(ground_truth)
        exact += int(prediction == ground_truth)
        count += 1
    return {'N': count, 'edits': edits, 'gt_characters': characters, 'exact': exact,
            'cer_micro': edits / characters if characters else None,
            'exact_accuracy': exact / count if count else None,
            'evaluation_error': 'empty_denominator' if not characters or not count else None}


def iou(a: list[float], b: list[float]) -> float:
    for box in (a, b):
        if len(box) != 4 or not all(math.isfinite(v) for v in box) or box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError('IoU requires valid nonempty half-open boxes')
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union
