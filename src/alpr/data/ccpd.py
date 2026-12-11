"""CCPD2019 filename parser, used only in data preparation/evaluation."""
from __future__ import annotations

import math
from pathlib import Path

from .charset import DIGITS, LETTERS, PROVINCES, encode_text


class AnnotationError(ValueError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def parse_filename(filename: str, width: int, height: int) -> dict:
    """Reject invalid source labels instead of silently repairing them."""
    fields = Path(filename).stem.split('-')
    if len(fields) != 7:
        raise AnnotationError('filename_fields')
    try:
        area, tilt, box, vertices, plate, brightness, blur = fields
        metadata = [float(area), *map(float, tilt.split('_')), float(brightness), float(blur)]
        if len(tilt.split('_')) != 2 or not all(math.isfinite(v) for v in metadata):
            raise AnnotationError('metadata_invalid')
        bbox_points = [[int(v) for v in point.split('&')] for point in box.split('_')]
        corners = [[int(v) for v in point.split('&')] for point in vertices.split('_')]
        indices = [int(v) for v in plate.split('_')]
    except (ValueError, OverflowError) as exc:
        if isinstance(exc, AnnotationError):
            raise
        raise AnnotationError('annotation_format') from exc
    if len(bbox_points) != 2 or any(len(p) != 2 for p in bbox_points):
        raise AnnotationError('bbox_format')
    (x1, y1), (x2, y2) = bbox_points
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise AnnotationError('bbox_bounds')
    if len(corners) != 4 or any(len(p) != 2 for p in corners):
        raise AnnotationError('corners_format')
    if any(not (0 <= x < width and 0 <= y < height) for x, y in corners):
        raise AnnotationError('corners_bounds')
    turns = []
    for i in range(4):
        a, b, c = corners[i], corners[(i + 1) % 4], corners[(i + 2) % 4]
        turns.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    if not (all(v > 0 for v in turns) or all(v < 0 for v in turns)):
        raise AnnotationError('corners_invalid_polygon')
    if len(indices) != 7:
        raise AnnotationError('unsupported_length')
    text = []
    for position, index in enumerate(indices):
        table = (PROVINCES if position == 0 else LETTERS if position == 1 else LETTERS + DIGITS) + ('O',)
        if not 0 <= index < len(table):
            raise AnnotationError('character_index')
        if table[index] == 'O':
            raise AnnotationError('sentinel_annotation')
        text.append(table[index])
    text = ''.join(text)
    encode_text(text)
    return {'bbox_xyxy': [float(x1), float(y1), float(x2), float(y2)],
            'raw_bbox_xyxy': [x1, y1, x2, y2],
            'corners_rb_lb_lt_rt': corners, 'plate_indices': indices,
            'plate_text_nfc': text, 'source_locator': filename}


def yolo_box(bbox: list[float], width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = bbox
    if not all(math.isfinite(v) for v in bbox) or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError('invalid bbox')
    return [(x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
            (x2 - x1) / width, (y2 - y1) / height]
