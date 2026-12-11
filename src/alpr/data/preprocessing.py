"""Pixel-only crop and OCR preprocessing; no parser or labels imported here."""
from __future__ import annotations

import hashlib
import math
import struct

import numpy as np
from PIL import Image

PREPROCESS_VERSION = 'gray32x160-bilinear-pad127-v1'


def validate_rgb(pixels: np.ndarray) -> None:
    if (not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8
            or pixels.ndim != 3 or pixels.shape[2] != 3 or min(pixels.shape[:2]) < 1):
        raise ValueError('expected nonempty uint8 RGB HxWx3 pixels')


def pixel_sha256(pixels: np.ndarray) -> str:
    validate_rgb(pixels)
    height, width = pixels.shape[:2]
    return hashlib.sha256(struct.pack('>II', height, width) + pixels.tobytes(order='C')).hexdigest()


def crop_rgb(pixels: np.ndarray, bbox: list[float]) -> np.ndarray:
    validate_rgb(pixels)
    if len(bbox) != 4 or not all(math.isfinite(v) for v in bbox):
        raise ValueError('invalid bbox')
    x1, y1, x2, y2 = bbox
    if x1 >= x2 or y1 >= y2:
        raise ValueError('empty or reversed bbox')
    height, width = pixels.shape[:2]
    left, top = max(0, math.floor(x1)), max(0, math.floor(y1))
    right, bottom = min(width, math.ceil(x2)), min(height, math.ceil(y2))
    if left >= right or top >= bottom:
        raise ValueError('empty crop after clamp')
    return pixels[top:bottom, left:right].copy()


def preprocess_crop(pixels: np.ndarray) -> np.ndarray:
    """Return float32 [1,32,160], all 40 CNN timesteps including padding are valid."""
    validate_rgb(pixels)
    height, width = pixels.shape[:2]
    gray = np.rint(np.sum(pixels.astype(np.float64) * [0.299, 0.587, 0.114], axis=2)).clip(0, 255).astype(np.uint8)
    resized_width = min(160, max(4, round(width * 32 / height)))
    resized = np.asarray(Image.fromarray(gray).resize((resized_width, 32), Image.Resampling.BILINEAR))
    padded = np.full((32, 160), 127, dtype=np.uint8)
    padded[:, :resized_width] = resized
    return (padded.astype(np.float32)[None, :, :] / np.float32(127.5)) - np.float32(1.0)
