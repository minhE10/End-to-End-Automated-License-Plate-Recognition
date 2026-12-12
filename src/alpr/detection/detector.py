"""YOLOv8n plate detector adapter (owner: B). Pixels in, original-pixel bboxes out.

Ultralytics performs letterbox(640) and maps boxes back to the original image,
so returned coordinates are already in original-image pixels.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..data.preprocessing import validate_rgb
from ..interfaces import RuntimeImage

CANDIDATE_CONF = 0.001   # detect() returns all candidates >= this; orchestrator applies runtime conf
RUNTIME_CONF = 0.25
NMS_IOU = 0.50
MAX_DET = 100


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def sort_detections(dets: list[dict]) -> list[dict]:
    """Deterministic order: score desc, then bbox lexicographic ascending."""
    return sorted(dets, key=lambda d: (-d['score'], *d['bbox_xyxy']))


def select_top1(dets: Sequence[Mapping[str, Any]], conf: float = RUNTIME_CONF) -> Mapping[str, Any] | None:
    """Top-1 by score among score>=conf; tie -> bbox lexicographic. No GT, no OCR."""
    kept = [d for d in dets if d['score'] >= conf]
    return sort_detections(list(kept))[0] if kept else None


class YoloDetector:
    """Implements alpr.interfaces.Detector."""

    def __init__(self, checkpoint: str | Path, device: str | int | None = None, imgsz: int = 640):
        from ultralytics import YOLO  # lazy: heavy dependency, only needed at inference
        self.checkpoint = str(checkpoint)
        if not Path(self.checkpoint).is_file():
            raise FileNotFoundError(f'detector checkpoint not found: {self.checkpoint}')
        self.checkpoint_sha256 = file_sha256(self.checkpoint)
        self.model = YOLO(self.checkpoint)
        self.device = device
        self.imgsz = imgsz

    def detect(self, image: RuntimeImage) -> list[dict]:
        validate_rgb(image.pixels)
        height, width = image.pixels.shape[:2]
        bgr = np.ascontiguousarray(image.pixels[:, :, ::-1])  # ultralytics numpy input is BGR: convert exactly once
        result = self.model.predict(bgr, imgsz=self.imgsz, conf=CANDIDATE_CONF, iou=NMS_IOU,
                                    max_det=MAX_DET, device=self.device, verbose=False)[0]
        dets: list[dict] = []
        if result.boxes is not None and len(result.boxes):
            xyxy = result.boxes.xyxy.cpu().numpy().astype(np.float64)
            scores = result.boxes.conf.cpu().numpy().astype(np.float64)
            for box, score in zip(xyxy, scores):
                x1, y1 = max(0.0, float(box[0])), max(0.0, float(box[1]))
                x2, y2 = min(float(width), float(box[2])), min(float(height), float(box[3]))
                if x1 >= x2 or y1 >= y2:
                    continue
                dets.append({'bbox_xyxy': [x1, y1, x2, y2], 'score': float(score)})
        return [{'sample_id': image.sample_id, 'detection_id': f'{image.sample_id}:d{i}',
                 'class_id': 0, 'bbox_xyxy': d['bbox_xyxy'], 'score': d['score'],
                 'detector_checkpoint_sha256': self.checkpoint_sha256}
                for i, d in enumerate(sort_detections(dets))]
