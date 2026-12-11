"""Group-disjoint splits. Near-duplicate candidates are conservatively grouped."""
from __future__ import annotations

import hashlib
import random
from collections import defaultdict

import numpy as np
from PIL import Image


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


class HammingIndex:
    """BK tree stores one representative per hash, avoiding all-pairs comparisons."""
    def __init__(self):
        self.root = None

    def neighbors(self, value: int, radius: int) -> list[int]:
        pending, result = ([self.root] if self.root else []), []
        while pending:
            key, representative, children = pending.pop()
            distance = (key ^ value).bit_count()
            if distance <= radius:
                result.append(representative)
            pending.extend(child for edge, child in children.items()
                           if distance - radius <= edge <= distance + radius)
        return result

    def add(self, value: int, representative: int) -> None:
        if self.root is None:
            self.root = (value, representative, {})
            return
        node = self.root
        while True:
            distance = (node[0] ^ value).bit_count()
            if distance == 0:
                return
            if distance not in node[2]:
                node[2][distance] = (value, representative, {})
                return
            node = node[2][distance]


def phash64(pixels: np.ndarray) -> int:
    gray = np.asarray(Image.fromarray(pixels).convert('L').resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    frequency = np.arange(32)[:, None]
    position = np.arange(32)[None, :]
    basis = np.cos(np.pi * (2 * position + 1) * frequency / 64)
    basis[0] *= 1 / np.sqrt(2)
    low = (basis @ gray @ basis.T)[:8, :8].ravel()
    bits = low > np.median(low[1:])
    result = 0
    for bit in bits:
        result = (result << 1) | int(bit)
    return result


def assign_groups(records: list[dict], radius: int = 4) -> dict:
    if not 0 <= radius <= 64:
        raise ValueError('Hamming radius must be between 0 and 64')
    union = UnionFind(len(records))
    exact_maps = {key: {} for key in ('image_sha256', 'pixel_sha256', 'plate_text_nfc')}
    indexes = {key: HammingIndex() for key in ('phash_image', 'phash_crop')}
    candidate_links = 0
    for i, record in enumerate(records):
        for key, mapping in exact_maps.items():
            value = record['annotation'][key] if key == 'plate_text_nfc' else record[key]
            if value in mapping:
                union.union(i, mapping[value])
            else:
                mapping[value] = i
        for key, index in indexes.items():
            value = record[key]
            for neighbor in index.neighbors(value, radius):
                union.union(i, neighbor)
                candidate_links += 1
            index.add(value, i)
    components = defaultdict(list)
    for i in range(len(records)):
        components[union.find(i)].append(i)
    for indices in components.values():
        # Source locators are preparation-only. Group ID exposes only their digest.
        names = sorted(records[i]['annotation']['source_locator'] for i in indices)
        group = hashlib.sha256(('\n'.join(names) + '\n').encode('utf-8')).hexdigest()
        for i in indices:
            records[i]['dedup_group_id'] = group
    return {'groups': len(components), 'near_candidate_links': candidate_links,
            'near_policy': 'conservative_union_no_cross_split_candidates',
            'scope': 'selected source pool only; not a claim about all CCPD'}


def group_split(records: list[dict], quotas: dict[str, int], seed: int = 42) -> dict[str, list[dict]]:
    if seed != 42 or set(quotas) != {'train', 'dev', 'test'} or any(v < 1 for v in quotas.values()):
        raise ValueError('require positive train/dev/test quotas and protocol seed 42')
    groups = defaultdict(list)
    for record in records:
        groups[record['dedup_group_id']].append(record)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    output = {split: [] for split in quotas}
    cursor = 0
    for split in ('test', 'dev', 'train'):
        while len(output[split]) < quotas[split] and cursor < len(keys):
            members = groups[keys[cursor]]
            for record in members:
                record['split'] = split
            output[split].extend(members)
            cursor += 1
        if len(output[split]) < quotas[split]:
            raise ValueError(f'insufficient groups for {split}: need {quotas[split]}, got {len(output[split])}; expand pool, never split a group')
    return output


def leakage_report(splits: dict[str, list[dict]]) -> dict:
    report = {}
    for a, b in (('train', 'dev'), ('train', 'test'), ('dev', 'test')):
        counts = {}
        for key in ('sample_id', 'image_sha256', 'pixel_sha256', 'dedup_group_id', 'plate_text_nfc'):
            def values(split):
                return {r['annotation'][key] if key == 'plate_text_nfc' else r[key] for r in splits[split]}
            counts[key] = len(values(a) & values(b))
        report[f'{a}-{b}'] = counts
    return {'pairs': report, 'pass': all(v == 0 for pair in report.values() for v in pair.values())}
