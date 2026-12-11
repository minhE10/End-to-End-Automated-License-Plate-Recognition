"""Portable loaders for training/evaluation bundles. Inference receives pixels only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from .preprocessing import pixel_sha256


def resolve_file(root: Path, relative: str) -> Path:
    name = PurePosixPath(relative)
    if name.is_absolute() or '..' in name.parts or '\\' in relative or ':' in relative:
        raise ValueError('expected relative bundle path without traversal')
    root = root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('missing file or bundle path escapes root')
    return path


def read_samples(bundle: Path, split: str) -> list[dict]:
    if split not in {'train', 'dev', 'test'}:
        raise ValueError('unknown split')
    path = resolve_file(bundle, f'annotations/{split}-samples.jsonl')
    samples = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    ids = [sample['sample_id'] for sample in samples]
    if len(set(ids)) != len(ids) or any(s['split'] != split for s in samples):
        raise ValueError('duplicate IDs or split mismatch')
    return samples


def load_pixels(bundle: Path, sample: dict, verify: bool = True) -> np.ndarray:
    path = resolve_file(bundle, sample['runtime_image_path'])
    if verify and hashlib.sha256(path.read_bytes()).hexdigest() != sample['image_sha256']:
        raise ValueError('image byte hash mismatch')
    with Image.open(path) as image:
        pixels = np.asarray(image.convert('RGB'))
    if verify and pixel_sha256(pixels) != sample['pixel_sha256']:
        raise ValueError('image pixel hash mismatch')
    return pixels
