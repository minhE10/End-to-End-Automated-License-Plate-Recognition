"""Prepare portable train/dev and separate test bundles from a mounted Base pool.

Preparation writes measured evidence but never signs off manual QA or a G1 gate.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import shutil
import uuid

import numpy as np
from PIL import Image, ImageDraw

from .audit import image_files, write_json
from .ccpd import AnnotationError, parse_filename, yolo_box
from .charset import canonical_bytes, charset_record
from .preprocessing import PREPROCESS_VERSION, crop_rgb, pixel_sha256, preprocess_crop
from .splitting import assign_groups, group_split, leakage_report, phash64
from .source_pool import atomic_json


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as handle:
        for record in records:
            handle.write(canonical_bytes(record))


def artifact(path: Path, root: Path, role: str) -> dict:
    return {'path': path.relative_to(root).as_posix(), 'sha256': file_sha256(path),
            'size_bytes': path.stat().st_size, 'role': role}


def schema_validator(contract_path: Path):
    from jsonschema import Draft202012Validator
    schema = json.loads(contract_path.read_text(encoding='utf-8'))
    def validate(kind, record):
        Draft202012Validator({'$ref': f'#/$defs/{kind}', '$defs': schema['$defs']}).validate(record)
    return validate


def prepare_data(source: Path, output: Path, contract_path: Path,
                 quotas: dict[str, int], pool_size: int = 10000,
                 preview: bool = False, source_reference: str = '',
                 source_version: str = '', resume: bool = False,
                 source_metadata: dict | None = None) -> dict:
    source, output = source.resolve(), output.resolve()
    if not source.is_dir():
        raise ValueError('source must be the extracted ccpd_base directory')
    if source.name.lower() != 'ccpd_base' and not preview:
        raise ValueError('select the verified ccpd_base directory; do not mix all CCPD subsets')
    if output == source or source in output.parents or output in source.parents:
        raise ValueError('source and output must be separate, non-nested directories')
    settings = {'prepare_version': 'prepare-resumable-v2', 'source': str(source),
                'quotas': quotas, 'pool_size': pool_size, 'preview': preview,
                'source_reference': source_reference, 'source_version': source_version,
                'source_metadata': source_metadata or {}}
    marker_path = output / 'prepare-checkpoint.json'
    if output.exists():
        if not resume or not marker_path.is_file():
            raise ValueError('output already exists; choose a new version directory to preserve frozen IDs/splits')
        marker = json.loads(marker_path.read_text(encoding='utf-8'))
        if marker['settings'] != settings:
            raise ValueError('preparation configuration changed; choose a new output version')
    else:
        marker = {'settings': settings, 'created_at': datetime.now(timezone.utc).isoformat()}
    if not preview and any(quotas.get(k, 0) < v for k, v in {'train': 5000, 'dev': 500, 'test': 500}.items()):
        raise ValueError('below minimum; use --preview for code smoke only, never G1 acceptance')
    if pool_size < sum(quotas.values()):
        raise ValueError('pool_size must be >= total quotas; increase it to allow grouped splitting')
    if set(quotas) != {'train', 'dev', 'test'} or any(v < 1 for v in quotas.values()):
        raise ValueError('positive train/dev/test quotas required')
    validate = schema_validator(contract_path)
    paths = image_files(source)
    if not paths:
        raise ValueError('no extracted images found; this command does not auto-extract archives')
    random.Random(42).shuffle(paths)
    paths = paths[:pool_size]
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(marker_path, marker)
    id_path = output / 'sample-ids.json'
    id_map = json.loads(id_path.read_text(encoding='utf-8')) if id_path.exists() else {}
    records, quarantine = [], []
    for i, path in enumerate(paths):
        relative = path.relative_to(source).as_posix()
        digest = file_sha256(path)
        try:
            with Image.open(path) as image:
                pixels = np.asarray(image.convert('RGB'))
            height, width = pixels.shape[:2]
            annotation = parse_filename(path.name, width, height)
            annotation['source_locator'] = relative
            records.append({
                '_source': path, '_source_sha256': digest,
                'image_sha256': digest, 'pixel_sha256': pixel_sha256(pixels),
                'sample_id': id_map.setdefault(relative, str(uuid.uuid4())), 'width_px': width, 'height_px': height,
                'annotation': annotation, 'phash_image': phash64(pixels),
                'phash_crop': phash64(crop_rgb(pixels, annotation['bbox_xyxy'])),
            })
        except (AnnotationError, OSError, ValueError, Image.DecompressionBombError) as exc:
            quarantine.append({'source_locator': relative, 'sha256': digest,
                               'reason': exc.reason if isinstance(exc, AnnotationError) else 'image_decode_or_dimensions',
                               'parser_version': 'ccpd-parser-v1'})
        if (i + 1) % 500 == 0:
            print(f'inventory {i + 1}/{len(paths)}', flush=True)
            atomic_json(id_path, id_map)
    atomic_json(id_path, id_map)
    # Reject conflicting labels for the same decoded image; retain one representative otherwise.
    by_pixel = defaultdict(list)
    for record in records:
        by_pixel[record['pixel_sha256']].append(record)
    kept, aliases = [], []
    for same_pixels in by_pixel.values():
        same_pixels.sort(key=lambda r: r['annotation']['source_locator'])
        if len({r['annotation']['plate_text_nfc'] for r in same_pixels}) > 1:
            for record in same_pixels:
                quarantine.append({'source_locator': record['annotation']['source_locator'],
                                   'sha256': record['image_sha256'], 'reason': 'conflicting_duplicate_labels',
                                   'parser_version': 'ccpd-parser-v1'})
            continue
        kept.append(same_pixels[0])
        for duplicate in same_pixels[1:]:
            aliases.append({'source_locator': duplicate['annotation']['source_locator'],
                            'representative': same_pixels[0]['annotation']['source_locator'],
                            'reason': 'duplicate_decoded_pixels'})
    records = sorted(kept, key=lambda r: r['annotation']['source_locator'])
    grouping = assign_groups(records)
    try:
        splits = group_split(records, quotas)
    except ValueError:
        # Keep inventory evidence even if grouping prevents sufficient split sizes.
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / 'preparation-failed.json', {
            'status': 'INSUFFICIENT_GROUPS', 'pool_N': len(paths), 'valid_unique_N': len(records),
            'grouping': grouping, 'quotas': quotas,
            'next_action': 'Choose a fresh output path and expand source pool; never break groups.'})
        write_jsonl(output / 'quarantine.jsonl', quarantine)
        raise
    leakage = leakage_report(splits)
    if not leakage['pass']:
        raise ValueError('cross-split overlap; export refused')
    output.mkdir(parents=True, exist_ok=True)
    public = output / 'train-dev'
    private = output / 'test-private'
    public.mkdir(exist_ok=True)
    private.mkdir(exist_ok=True)
    inventory = []
    export_samples, export_crops = {}, {}
    now = marker['created_at']
    for split in ('train', 'dev', 'test'):
        bundle = private if split == 'test' else public
        samples, crops, labels = [], [], []
        role = 'test_gold' if split == 'test' else 'train_label' if split == 'train' else 'dev_gold'
        for position, record in enumerate(splits[split], 1):
            sample_id = record['sample_id']
            destination = bundle / 'images' / split / (sample_id + record['_source'].suffix.lower())
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(record['_source'], destination)
            if file_sha256(destination) != record['image_sha256']:
                raise ValueError('source changed during export; discard this output and investigate')
            sample = {
                'contract_version': 'alpr-contract-v1', 'sample_id': sample_id, 'image_id': sample_id,
                'runtime_image_path': destination.relative_to(bundle).as_posix(),
                'image_sha256': record['image_sha256'], 'pixel_sha256': record['pixel_sha256'],
                'width_px': record['width_px'], 'height_px': record['height_px'],
                'subset': 'ccpd_base', 'split': split, 'dedup_group_id': record['dedup_group_id'],
                'annotation': record['annotation'],
            }
            validate('Sample', sample)
            samples.append(sample)
            inventory.append(artifact(destination, output, 'runtime'))
            normalized = yolo_box(record['annotation']['bbox_xyxy'], record['width_px'], record['height_px'])
            label = {'sample_id': sample_id, 'image_id': sample_id, 'split': split,
                     'class_id': 0, 'bbox_cxcywh_norm': normalized, 'image_sha256': record['image_sha256']}
            validate('DetectorLabel', label)
            labels.append(label)
            label_path = bundle / 'labels' / split / f'{sample_id}.txt'
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_bytes(('0 ' + ' '.join(f'{v:.12g}' for v in normalized) + '\n').encode('utf-8'))
            inventory.append(artifact(label_path, output, role))
            if split != 'test':
                with Image.open(destination) as image:
                    pixels = np.asarray(image.convert('RGB'))
                pixels = crop_rgb(pixels, sample['annotation']['bbox_xyxy'])
                preprocess_crop(pixels)  # validate shape/range path; persist raw RGB crop for shared preprocessing.
                crop_path = bundle / 'crops' / split / f'{sample_id}.png'
                crop_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(pixels).save(crop_path)
                crop = {
                    'crop_id': f'{sample_id}-gt', 'sample_id': sample_id, 'image_id': sample_id,
                    'split': split, 'crop_kind': 'gt_bbox', 'path': crop_path.relative_to(bundle).as_posix(),
                    'sha256': file_sha256(crop_path), 'bbox_xyxy': sample['annotation']['bbox_xyxy'],
                    'parent_image_sha256': sample['image_sha256'], 'preprocess_version': PREPROCESS_VERSION,
                    'detector_checkpoint_sha256': None, 'plate_text_nfc': sample['annotation']['plate_text_nfc'],
                }
                validate('OCRCrop', crop)
                crops.append(crop)
                inventory.append(artifact(crop_path, output, role))
            if position % 500 == 0:
                print(f'export {split}: {position}/{len(splits[split])}', flush=True)
        for name, values in [('samples', samples), ('detector-labels', labels), ('crops', crops)]:
            if name == 'crops' and split == 'test':
                continue
            path = bundle / 'annotations' / f'{split}-{name}.jsonl'
            write_jsonl(path, values)
            inventory.append(artifact(path, output, role))
        export_samples[split], export_crops[split] = samples, crops
    charset = charset_record()
    validate('Charset', charset)
    for bundle in (public, private):
        write_json(bundle / 'charset.json', charset)
        inventory.append(artifact(bundle / 'charset.json', output, 'manifest'))
    # Pin source pool, not an invented upstream archive checksum.
    source_path = output / 'source-inventory.jsonl'
    write_jsonl(source_path, [{'path': p.relative_to(source).as_posix(), 'sha256': file_sha256(p),
                             'size_bytes': p.stat().st_size} for p in paths])
    provenance = {'source_reference': source_reference, 'source_version': source_version,
                  'pool_inventory_sha256': file_sha256(source_path),
                  'original_archive_identity': 'NOT_VERIFIED', 'created_at': now,
                  'measured_source_metadata': source_metadata or {}}
    write_json(output / 'source-reference.json', provenance)
    source_manifest = {
        'contract_version': 'alpr-contract-v1', 'manifest_version': 'alpr-manifest-v1',
        'status': 'TEMPLATE_NOT_A_RELEASE', 'created_at': now,
        'dataset_version': 'CCPD2019', 'upstream_url': 'https://github.com/detectRecog/CCPD',
        'upstream_commit': (source_metadata or {}).get('upstream_commit') or None,
        'archive_url': source_reference or None,
        'archive_sha256': (source_metadata or {}).get('archive_sha256'),
        'license_reference': 'https://github.com/detectRecog/CCPD/blob/master/LICENSE',
        'files': [artifact(source_path, output, 'evidence'),
                  artifact(output / 'source-reference.json', output, 'evidence')],
    }
    validate('SourceManifest', source_manifest)
    write_json(output / 'source-manifest.json', source_manifest)
    members = {s: sorted(r['sample_id'] for r in export_samples[s]) for s in ('train', 'dev', 'test')}
    counts = {s: len(members[s]) for s in members}
    split_manifest = {
        'contract_version': 'alpr-contract-v1', 'protocol_version': 'alpr-custom-base-group-v1',
        'data_version': 'alpr-data-v1', 'seed': 42, 'sampling_version': 'sorted-pool-shuffle42-v1',
        'dedup_version': 'pixel-text-conservative-phash64-v1',
        'source_manifest_sha256': file_sha256(output / 'source-manifest.json'),
        'members': members, 'counts': counts,
        'membership_sha256': hashlib.sha256(canonical_bytes(members)).hexdigest(),
        'quarantine_count': len(quarantine),
    }
    validate('SplitManifest', split_manifest)
    write_json(output / 'split-manifest.json', split_manifest)
    # Portable lists for Ultralytics: B renders data.yaml with the mounted bundle's current path.
    for split in ('train', 'dev'):
        (public / f'{split}.txt').write_bytes(('\n'.join('./' + s['runtime_image_path'] for s in export_samples[split]) + '\n').encode())
    write_json(public / 'dataset-config.json', {'train': 'images/train', 'val': 'images/dev',
                                               'names': {'0': 'plate'},
                                               'split_manifest_sha256': file_sha256(output / 'split-manifest.json')})
    write_json(public / 'split-manifest.json', split_manifest)
    # QA templates have no automatic "correct" ticks. Test samples never enter this list.
    candidates = export_samples['train'] + export_samples['dev']
    random.Random(42).shuffle(candidates)
    random_qa = candidates[:80]
    random_ids = {s['sample_id'] for s in random_qa}
    hard_qa = sorted((s for s in candidates if s['sample_id'] not in random_ids),
                     key=lambda s: ((s['annotation']['bbox_xyxy'][2] - s['annotation']['bbox_xyxy'][0])
                                    * (s['annotation']['bbox_xyxy'][3] - s['annotation']['bbox_xyxy'][1])
                                    / (s['width_px'] * s['height_px']), s['sample_id']))[:20]
    qa = []
    for category, selection in [('random', random_qa), ('small_plate', hard_qa)]:
        for sample in selection:
            qa.append({'sample_id': sample['sample_id'], 'selection': category,
                       'expected_text': sample['annotation']['plate_text_nfc'],
                       'bbox_correct': None, 'text_correct': None, 'reviewer': None, 'notes': ''})
    qa_path = output / 'qa-review.json'
    if qa_path.exists():
        previous_qa = json.loads(qa_path.read_text(encoding='utf-8'))
        if {row['sample_id'] for row in previous_qa} != {row['sample_id'] for row in qa}:
            raise ValueError('QA sample set changed; refusing to overwrite reviewer work')
    else:
        write_json(qa_path, qa)
    for i, sample in enumerate(random_qa[:20]):
        with Image.open(public / sample['runtime_image_path']) as image:
            picture = image.convert('RGB')
        ImageDraw.Draw(picture).rectangle(sample['annotation']['bbox_xyxy'], outline='red', width=3)
        picture.thumbnail((800, 800))
        target = output / 'qa-previews' / f'{i:02d}-{sample["sample_id"]}.png'
        target.parent.mkdir(exist_ok=True)
        picture.save(target)
    write_json(public / 'smoke20.json', [s['sample_id'] for s in random_qa[:20]])
    write_jsonl(output / 'quarantine.jsonl', quarantine)
    write_jsonl(output / 'duplicate-aliases.jsonl', aliases)
    write_json(output / 'leakage-report.json', leakage)
    write_json(output / 'grouping-report.json', grouping)
    data_manifest = {
        'contract_version': 'alpr-contract-v1', 'manifest_version': 'alpr-manifest-v1',
        'status': 'TEMPLATE_NOT_A_RELEASE', 'created_at': now, 'data_version': 'alpr-data-v1',
        'source_manifest_sha256': split_manifest['source_manifest_sha256'],
        'split_manifest_sha256': file_sha256(output / 'split-manifest.json'),
        'charset_sha256': file_sha256(public / 'charset.json'), 'parser_version': 'ccpd-parser-v1',
        'inventory': inventory, 'counts': {**counts, 'quarantine': len(quarantine)},
    }
    validate('DataManifest', data_manifest)
    write_json(output / 'data-manifest.json', data_manifest)
    result = {
        'status': 'PREVIEW' if preview else 'PREPARED_PENDING_ACCEPTANCE', 'G1': 'CHƯA ĐẠT',
        'counts': counts, 'source_pool_N': len(paths), 'quarantine_N': len(quarantine),
        'quarantine_reasons': dict(Counter(r['reason'] for r in quarantine)), 'duplicate_aliases_N': len(aliases),
        'minimum_counts_pass': all(counts[k] >= v for k, v in {'train': 5000, 'dev': 500, 'test': 500}.items()),
        'leakage_pass': leakage['pass'], 'schema_validation': 'PASS',
        'pending': ['source provenance and upstream identity confirmation',
                    'independent QA100 incl. parser-error fixtures', 'recipient offline smoke and sign-off'],
        'train_dev_bundle': 'train-dev', 'test_bundle': 'test-private',
        'sharing': 'Keep test-private and preparation evidence separate; B/C attach train-dev only.',
    }
    write_json(output / 'preparation-report.json', result)
    return result
