"""YOLOv8n plate detector adapter (owner: B). Pixels in, original-pixel bboxes out.

Ultralytics performs letterbox(640) and maps boxes back to the original image,
so returned coordinates are already in original-image pixels.

The checkpoint is verified (SHA256 + task + single class `plate`) BEFORE it is used; a wrong
checkpoint is rejected instead of silently labelling every class as plate.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..data.preprocessing import validate_rgb
from ..interfaces import RuntimeImage

CANDIDATE_CONF = 0.001   # detect() returns all candidates >= this; orchestrator applies runtime conf
RUNTIME_CONF = 0.25
NMS_IOU = 0.50
MAX_DET = 100
EXPECTED_TASK = 'detect'
EXPECTED_NAMES = {0: 'plate'}


class CheckpointError(ValueError):
    """Checkpoint is missing, has a wrong hash, or is not the single-class plate detector."""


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


def _default_loader(path: str) -> Any:
    from ultralytics import YOLO  # lazy: heavy dependency, only needed at inference
    return YOLO(path)


def check_model_head(model: Any) -> None:
    """Reject anything that is not a single-class `plate` detection model."""
    task = getattr(model, 'task', None)
    if task != EXPECTED_TASK:
        raise CheckpointError(f'expected task {EXPECTED_TASK!r}, got {task!r}')
    names = getattr(model, 'names', None)
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))
    if not isinstance(names, Mapping) or {int(k): v for k, v in names.items()} != EXPECTED_NAMES:
        raise CheckpointError(f'expected classes {EXPECTED_NAMES!r}, got {names!r}')


class YoloDetector:
    """Implements alpr.interfaces.Detector.

    expected_sha256: SHA256 the checkpoint must have (from the model manifest/config). It is checked
    before the checkpoint is deserialized. Pass None only for ad-hoc experiments.
    """

    def __init__(self, checkpoint: str | Path, expected_sha256: str | None, device: str | int | None = None,
                 imgsz: int = 640, model_loader: Callable[[str], Any] | None = None):
        self.checkpoint = str(checkpoint)
        if not Path(self.checkpoint).is_file():
            raise CheckpointError(f'detector checkpoint not found: {self.checkpoint}')
        self.checkpoint_sha256 = file_sha256(self.checkpoint)
        if expected_sha256 is not None and self.checkpoint_sha256 != expected_sha256.lower():
            raise CheckpointError(f'checkpoint sha256 mismatch: expected {expected_sha256}, got {self.checkpoint_sha256}')
        self.model = (model_loader or _default_loader)(self.checkpoint)
        check_model_head(self.model)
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
            classes = result.boxes.cls.cpu().numpy().astype(np.int64)
            for box, score, cls in zip(xyxy, scores, classes):
                if int(cls) != 0:  # defensive: only class 0 (plate) may become a detection
                    continue
                x1, y1 = max(0.0, float(box[0])), max(0.0, float(box[1]))
                x2, y2 = min(float(width), float(box[2])), min(float(height), float(box[3]))
                if x1 >= x2 or y1 >= y2:
                    continue
                dets.append({'bbox_xyxy': [x1, y1, x2, y2], 'score': float(score)})
        return [{'sample_id': image.sample_id, 'detection_id': f'{image.sample_id}:d{i}',
                 'class_id': 0, 'bbox_xyxy': d['bbox_xyxy'], 'score': d['score'],
                 'detector_checkpoint_sha256': self.checkpoint_sha256}
                for i, d in enumerate(sort_detections(dets))]
