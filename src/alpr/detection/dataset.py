"""Dev/train sample reader pinned to the released split manifest (owner: B).

read_samples() alone only checks duplicates; a truncated bundle would still evaluate "successfully"
on a wrong denominator. Here the sample IDs must equal the split manifest membership exactly.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..data.loading import read_samples, resolve_file


class SplitMismatchError(ValueError):
    """Bundle samples do not match the pinned split manifest."""


def read_pinned_samples(bundle: str | Path, split: str, expected_split_manifest_sha256: str | None = None) -> list[dict]:
    bundle = Path(bundle)
    split_path = resolve_file(bundle, 'split-manifest.json')
    split_bytes = split_path.read_bytes()
    actual_hash = hashlib.sha256(split_bytes).hexdigest()
    meta_path = bundle / 'bundle-metadata.json'
    if meta_path.is_file():
        meta_hash = json.loads(meta_path.read_text(encoding='utf-8')).get('split_manifest_sha256')
        if meta_hash and meta_hash != actual_hash:
            raise SplitMismatchError(f'split-manifest.json hash {actual_hash} != bundle-metadata {meta_hash}')
    if expected_split_manifest_sha256 and expected_split_manifest_sha256.lower() != actual_hash:
        raise SplitMismatchError(f'split-manifest.json hash {actual_hash} != pinned {expected_split_manifest_sha256}')
    manifest = json.loads(split_bytes.decode('utf-8'))
    members = manifest['members'].get(split)
    if members is None:
        raise SplitMismatchError(f'split {split!r} not in split manifest')
    expected_count = manifest.get('counts', {}).get(split)
    if expected_count is not None and expected_count != len(members):
        raise SplitMismatchError(f'manifest counts[{split}]={expected_count} but members has {len(members)}')

    samples = read_samples(bundle, split)  # also rejects duplicate IDs and wrong split labels
    ids = [s['sample_id'] for s in samples]
    expected, found = set(members), set(ids)
    if len(expected) != len(members):
        raise SplitMismatchError('split manifest members contain duplicate IDs')
    if found != expected or len(ids) != len(members):
        missing, extra = sorted(expected - found), sorted(found - expected)
        raise SplitMismatchError(f'{split}: samples do not match split manifest '
                                 f'(expected {len(members)}, found {len(ids)}, missing {len(missing)}, '
                                 f'extra {len(extra)}; e.g. missing={missing[:3]} extra={extra[:3]})')
    return samples
