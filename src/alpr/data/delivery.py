"""Validate and package A's handoff; manual review is never auto-approved."""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import html
import io
import json
from pathlib import Path
import shutil
import unicodedata
import zipfile

from PIL import Image, ImageDraw
import numpy as np

from .charset import canonical_bytes, charset_record
from .loading import load_pixels, read_samples, resolve_file
from .prepare import file_sha256, schema_validator
from .preprocessing import crop_rgb, preprocess_crop
from .source_pool import atomic_json
from .splitting import leakage_report


def verify_bundle(output: Path, contract: Path) -> dict:
    """Recompute hashes, validate records/FKs, YOLO labels and split denominators."""
    validate = schema_validator(contract)
    manifest = json.loads((output / 'data-manifest.json').read_text(encoding='utf-8'))
    validate('DataManifest', manifest)
    split = json.loads((output / 'split-manifest.json').read_text(encoding='utf-8'))
    validate('SplitManifest', split)
    source = json.loads((output / 'source-manifest.json').read_text(encoding='utf-8'))
    validate('SourceManifest', source)
    for item in source['files']:
        path = resolve_file(output, item['path'])
        if path.stat().st_size != item['size_bytes'] or file_sha256(path) != item['sha256']:
            raise ValueError('source provenance artifact mismatch')
    if file_sha256(output / 'source-manifest.json') != manifest['source_manifest_sha256']:
        raise ValueError('source manifest hash mismatch')
    if file_sha256(output / 'split-manifest.json') != manifest['split_manifest_sha256']:
        raise ValueError('split manifest hash mismatch')
    if file_sha256(output / 'train-dev/charset.json') != manifest['charset_sha256']:
        raise ValueError('charset file hash mismatch')
    if split['source_manifest_sha256'] != manifest['source_manifest_sha256']:
        raise ValueError('split/source provenance mismatch')
    for bundle in ('train-dev', 'test-private'):
        charset = json.loads((output / bundle / 'charset.json').read_text(encoding='utf-8'))
        validate('Charset', charset)
        if charset != charset_record():
            raise ValueError('charset differs from pinned CCPD/CTC vocabulary')
    import hashlib
    if hashlib.sha256(canonical_bytes(split['members'])).hexdigest() != split['membership_sha256']:
        raise ValueError('split membership hash mismatch')
    for i, item in enumerate(manifest['inventory'], 1):
        path = resolve_file(output, item['path'])
        if path.stat().st_size != item['size_bytes'] or file_sha256(path) != item['sha256']:
            raise ValueError(f'artifact mismatch: {item["path"]}')
        if i % 2000 == 0:
            print(f'verify artifacts: {i}/{len(manifest["inventory"])}', flush=True)
    samples = {}
    for name in ('train', 'dev', 'test'):
        root = output / ('test-private' if name == 'test' else 'train-dev')
        rows = read_samples(root, name)
        for record in rows:
            validate('Sample', record)
            if record['sample_id'] != record['image_id']:
                raise ValueError('sample/image ID mismatch')
        if sorted(row['sample_id'] for row in rows) != split['members'][name]:
            raise ValueError('annotation IDs differ from frozen split')
        if len(rows) != split['counts'][name] or len(rows) != manifest['counts'][name]:
            raise ValueError('count denominator mismatch')
        samples[name] = rows
        labels = [json.loads(line) for line in (root / f'annotations/{name}-detector-labels.jsonl').read_text(encoding='utf-8').splitlines()]
        if {row['sample_id'] for row in labels} != {row['sample_id'] for row in rows} or len(labels) != len(rows):
            raise ValueError('YOLO inventory ID mismatch')
        for label in labels:
            validate('DetectorLabel', label)
            line = resolve_file(root, f'labels/{name}/{label["sample_id"]}.txt').read_text().split()
            if len(line) != 5 or line[0] != '0' or any(abs(float(a) - b) > 1e-9 for a, b in zip(line[1:], label['bbox_cxcywh_norm'])):
                raise ValueError('YOLO text label differs from canonical record')
        if name != 'test':
            parent = {row['sample_id']: row for row in rows}
            crops = [json.loads(line) for line in (root / f'annotations/{name}-crops.jsonl').read_text(encoding='utf-8').splitlines()]
            if len(crops) != len(parent) or {row['sample_id'] for row in crops} != set(parent):
                raise ValueError('crop ID coverage mismatch')
            for crop in crops:
                validate('OCRCrop', crop)
                sample = parent[crop['sample_id']]
                if (crop['split'] != sample['split'] or crop['parent_image_sha256'] != sample['image_sha256']
                        or crop['plate_text_nfc'] != sample['annotation']['plate_text_nfc']):
                    raise ValueError('crop parent/split/text mismatch')
    leak = leakage_report(samples)
    if not leak['pass']:
        raise ValueError('cross-split leakage detected')
    if (output / 'train-dev/images/test').exists() or (output / 'train-dev/annotations/test-samples.jsonl').exists():
        raise ValueError('test data present in public train/dev bundle')
    for sample in samples['train'][:20]:
        pixels = load_pixels(output / 'train-dev', sample)
        tensor = preprocess_crop(crop_rgb(pixels, sample['annotation']['bbox_xyxy']))
        if tensor.shape != (1, 32, 160):
            raise ValueError('OCR preprocessing shape mismatch')
    return {'status': 'PASS', 'artifact_N': len(manifest['inventory']),
            'counts': {key: len(rows) for key, rows in samples.items()},
            'schema_hash_fk_yolo_crop_checks': 'PASS', 'leakage': leak,
            'smoke_N': min(20, len(samples['train'])),
            'data_manifest_sha256': file_sha256(output / 'data-manifest.json')}


def save_reviews(output: Path, reviews: list[dict], reviewer: str) -> dict:
    if not reviewer.strip():
        raise ValueError('reviewer name required')
    path = output / 'qa-review.json'
    rows = json.loads(path.read_text(encoding='utf-8'))
    indexed = {row['sample_id']: row for row in rows}
    if len({review['sample_id'] for review in reviews}) != len(reviews):
        raise ValueError('duplicate review IDs')
    for review in reviews:
        if review['sample_id'] not in indexed or type(review.get('bbox_correct')) is not bool:
            raise ValueError('known sample ID and explicit boolean bbox review required')
        observed = unicodedata.normalize('NFC', review.get('observed_text', ''))
        if not observed:
            raise ValueError('type the observed plate text; do not auto-copy parser output')
        row = indexed[review['sample_id']]
        row.update(observed_text=observed, bbox_correct=review['bbox_correct'],
                   text_correct=observed == row['expected_text'], reviewer=reviewer.strip(),
                   notes=review.get('notes', ''))
    atomic_json(path, rows)
    return qa_status(output)


def qa_status(output: Path) -> dict:
    rows = json.loads((output / 'qa-review.json').read_text(encoding='utf-8'))
    samples = {sample['sample_id']: sample for split in ('train', 'dev')
               for sample in read_samples(output / 'train-dev', split)}
    unique = len({row['sample_id'] for row in rows}) == len(rows)
    def passed(row):
        sample = samples.get(row['sample_id'])
        if sample is None or row['expected_text'] != sample['annotation']['plate_text_nfc']:
            return False
        observed = unicodedata.normalize('NFC', row.get('observed_text', ''))
        return (row.get('bbox_correct') is True and row.get('text_correct') is True
                and bool(row.get('reviewer', '').strip()) and bool(observed)
                and observed == row['expected_text'])
    valid = [row for row in rows if passed(row)]
    return {'N': len(rows), 'reviewed_pass': len(valid),
            'random_pass': sum(row['selection'] == 'random' for row in valid),
            'difficult_pass': sum(row['selection'] != 'random' for row in valid),
            'pass': unique and len(rows) == 100 and len(valid) == 100
                    and sum(row['selection'] == 'random' for row in valid) == 80}


def qa_html(output: Path, page: int | None = None, page_size: int = 10) -> str:
    """Browser-rendered UTF-8 text, full-image bbox and crop for independent review."""
    rows = json.loads((output / 'qa-review.json').read_text(encoding='utf-8'))
    if page is not None:
        if page < 0:
            raise ValueError('page must be nonnegative')
        rows = rows[page * page_size:(page + 1) * page_size]
    samples = {sample['sample_id']: sample for split in ('train', 'dev')
               for sample in read_samples(output / 'train-dev', split)}
    blocks = ['<!doctype html><meta charset="utf-8"><title>A — QA review</title>',
              '<style>body{font:16px sans-serif}article{border:1px solid #aaa;padding:12px;margin:12px 0}img{max-width:100%;vertical-align:top}code{overflow-wrap:anywhere}</style>',
              '<p>Inspect the plate pixels independently; type observed_text and confirm the bbox. Parser text below is a comparison reference, not an independent gold label.</p>']
    for row in rows:
        sample = samples[row['sample_id']]
        pixels = load_pixels(output / 'train-dev', sample)
        full = Image.fromarray(pixels)
        ImageDraw.Draw(full).rectangle(sample['annotation']['bbox_xyxy'], outline='red', width=3)
        full.thumbnail((640, 640))
        crop = Image.fromarray(crop_rgb(pixels, sample['annotation']['bbox_xyxy']))
        scale = min(600 / crop.width, 140 / crop.height)
        if scale > 1:
            crop = crop.resize((round(crop.width * scale), round(crop.height * scale)))
        else:
            crop.thumbnail((600, 140))
        def embedded(image):
            buffer = io.BytesIO()
            image.save(buffer, format='PNG')
            return base64.b64encode(buffer.getvalue()).decode('ascii')
        blocks.append(f'<article><code>{html.escape(row["sample_id"])}</code> — {html.escape(row["selection"])}'
                      f'<p>Parser text: <strong>{html.escape(row["expected_text"])}</strong></p>'
                      f'<img src="data:image/png;base64,{embedded(full)}" alt="bbox overlay"> '
                      f'<img src="data:image/png;base64,{embedded(crop)}" alt="plate crop"></article>')
    return '\n'.join(blocks)


def make_consumer_files(output: Path, code_root: Path, snapshot: str) -> None:
    public = output / 'train-dev'
    paths = ['src/alpr/__init__.py', 'src/alpr/interfaces.py', 'src/alpr/data/__init__.py',
             'src/alpr/data/charset.py', 'src/alpr/data/preprocessing.py', 'src/alpr/data/loading.py',
             'src/alpr/evaluation/__init__.py', 'src/alpr/evaluation/metrics.py']
    for relative in paths:
        target = public / 'consumer-code' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(code_root / relative, target)
    manifest = json.loads((output / 'data-manifest.json').read_text(encoding='utf-8'))
    metadata = {
        'code_snapshot': snapshot, 'data_version': manifest['data_version'],
        'split_manifest_sha256': manifest['split_manifest_sha256'],
        'charset_sha256': manifest['charset_sha256'],
        'source_manifest_sha256': manifest['source_manifest_sha256']}
    atomic_json(public / 'bundle-metadata.json', metadata)
    atomic_json(output / 'test-private/bundle-metadata.json', metadata)
    shutil.copyfile(output / 'split-manifest.json', output / 'test-private/split-manifest.json')
    (public / 'README.txt').write_text(
        'B/C attach only this train-dev Dataset and pin its Kaggle version.\n'
        'YOLO: create data.yaml in /kaggle/working with path=<actual mounted bundle>, '
        'train=images/train, val=images/dev, names={0: plate}.\n'
        'OCR: annotations/train-crops.jsonl and dev-crops.jsonl; crop paths are relative to this bundle.\n'
        'Add consumer-code/src to sys.path for shared charset/preprocessing/loaders.\n'
        'Inference receives pixels plus opaque ID, never the annotation record or source filename.\n'
        'No test images or test gold are included. B exports predicted DEV crops for C separately.\n', encoding='utf-8')
    atomic_json(public / 'consumer-code-manifest.json', {
        'code_snapshot': snapshot,
        'files': [{'path': path.relative_to(public).as_posix(), 'sha256': file_sha256(path)}
                  for path in sorted((public / 'consumer-code').rglob('*.py'))]})


def summarize_dataset(output: Path) -> dict:
    from collections import Counter
    report = {}
    for split in ('train', 'dev', 'test'):
        bundle = output / ('test-private' if split == 'test' else 'train-dev')
        samples = read_samples(bundle, split)
        areas = []
        metadata = []
        for sample in samples:
            x1, y1, x2, y2 = sample['annotation']['bbox_xyxy']
            areas.append((x2 - x1) * (y2 - y1) / (sample['width_px'] * sample['height_px']))
            # Preserve raw source metadata; no unverified units or model features.
            fields = Path(sample['annotation']['source_locator']).stem.split('-')
            metadata.append({'sample_id': sample['sample_id'], 'raw_area': fields[0],
                             'raw_tilt': fields[1], 'raw_brightness': fields[5], 'raw_blur': fields[6]})
        report[split] = {
            'N': len(samples), 'unique_plate_texts': len({s['annotation']['plate_text_nfc'] for s in samples}),
            'province_counts': dict(Counter(s['annotation']['plate_text_nfc'][0] for s in samples)),
            'plate_length_counts': dict(Counter(str(len(s['annotation']['plate_text_nfc'])) for s in samples)),
            'bbox_area_fraction_quantiles': dict(zip(['min', 'q25', 'median', 'q75', 'max'],
                                                     np.quantile(areas, [0, .25, .5, .75, 1]).tolist())),
        }
        atomic_json(bundle / f'{split}-source-metadata.json', metadata)
    atomic_json(output / 'dataset-statistics.json', report)
    return report


def assess_handoff(output: Path, contract: Path, selfcheck: dict, source_version: str,
                   source_reviewed: bool = False, recipient: str = '',
                   recipient_confirmed: bool = False) -> dict:
    automated = verify_bundle(output, contract)
    qa = qa_status(output)
    source = json.loads((output / 'source-manifest.json').read_text(encoding='utf-8'))
    import re
    provenance = (source_reviewed is True and bool(source_version.strip())
                  and bool(re.fullmatch(r'[a-f0-9]{40}', source.get('upstream_commit') or ''))
                  and bool(re.fullmatch(r'[a-f0-9]{64}', source.get('archive_sha256') or '')))
    minimum = all(automated['counts'][key] >= value for key, value in {'train': 5000, 'dev': 500, 'test': 500}.items())
    recorded = json.loads((output / 'source-reference.json').read_text(encoding='utf-8'))
    snapshot = recorded.get('measured_source_metadata', {}).get('producer_snapshot')
    fixtures = (selfcheck.get('status') == 'PASS' and selfcheck.get('tests', 0) >= 20
                and bool(snapshot) and selfcheck.get('snapshot') == snapshot)
    ready = minimum and provenance and fixtures and qa['pass']
    if recorded['source_version'] != source_version:
        raise ValueError('source version differs from prepared data; use the recorded frozen version')
    if ready:
        source['status'] = 'READY'
        validate = schema_validator(contract)
        validate('SourceManifest', source)
        atomic_json(output / 'source-manifest.json', source)
        split = json.loads((output / 'split-manifest.json').read_text(encoding='utf-8'))
        split['source_manifest_sha256'] = file_sha256(output / 'source-manifest.json')
        atomic_json(output / 'split-manifest.json', split)
        atomic_json(output / 'train-dev/split-manifest.json', split)
        manifest = json.loads((output / 'data-manifest.json').read_text(encoding='utf-8'))
        manifest.update(status='READY', source_manifest_sha256=split['source_manifest_sha256'],
                        split_manifest_sha256=file_sha256(output / 'split-manifest.json'))
        validate('DataManifest', manifest)
        atomic_json(output / 'data-manifest.json', manifest)
        automated = verify_bundle(output, contract)
    confirmed = recipient_confirmed is True and bool(recipient.strip())
    report = {'created_at': datetime.now(timezone.utc).isoformat(),
              'G1': 'PASS' if ready and confirmed else 'CHƯA ĐẠT',
              'ready_for_recipient_smoke': ready, 'recipient_confirmed': confirmed,
              'recipient': recipient, 'minimum_pass': minimum, 'provenance_reviewed': provenance,
              'fixtures_pass': fixtures, 'qa': qa, 'automated': automated,
              'source_limit': 'Pinned mirror archive, not proof of byte identity to original distribution.'}
    atomic_json(output / 'handoff-status.json', report)
    lines = ['# A → B: biên bản dữ liệu', '',
             f'- G1: {report["G1"]}', f'- Sẵn sàng người nhận chạy smoke: {ready}',
             f'- Người nhận: {recipient or "CHƯA XÁC NHẬN"}',
             f'- Đã xác nhận nhận: {confirmed}',
             f'- Train/dev/test: {automated["counts"]}',
             f'- QA đúng: {qa["reviewed_pass"]}/{qa["N"]}',
             f'- Nguồn/version: {recorded["source_reference"]} / {source_version}',
             f'- Archive SHA256: {source.get("archive_sha256")}',
             f'- Data manifest SHA256: {automated["data_manifest_sha256"]}',
             f'- Split manifest SHA256: {file_sha256(output / "split-manifest.json")}',
             '', 'B/C nhận gói train-dev; test-private giữ riêng cho D sau model/config freeze.',
             'YOLO: images/train, images/dev, labels/train, labels/dev; tạo YAML với mount thực tế.',
             'OCR: annotations/train-crops.jsonl và dev-crops.jsonl; crop RGB + shared preprocess.',
             'Người nhận kiểm hash, overlay bbox, load một batch và đối chiếu charset.',
             '', 'Nguồn là mirror Kaggle đã pin hash; chưa chứng minh giống byte phân phối gốc.',
             'Chưa huấn luyện detector/CRNN. CER/E2E/mAP/latency mô hình: CHƯA ĐO.',
             'Known issues cần ghi bổ sung khi kiểm nhận: ____________________', '']
    (output / 'W1_A_to_B.md').write_text('\n'.join(lines), encoding='utf-8')
    return report


def package_handoff(output: Path, exports: Path, status: dict) -> dict:
    """Make concrete ZIPs; never publish, share or send anything automatically."""
    if not status.get('ready_for_recipient_smoke'):
        raise ValueError('finish automated checks, source review and QA100 before packaging')
    exports.mkdir(parents=True, exist_ok=True)
    result = {}
    for folder, name in [('train-dev', 'alpr-train-dev.zip'), ('test-private', 'alpr-test-private.zip')]:
        root = output / folder
        files = sorted(path for path in root.rglob('*') if path.is_file())
        required = sum(path.stat().st_size for path in files)
        if shutil.disk_usage(exports).free < required + 1024**3:
            raise ValueError('not enough workspace to package; current bundle files are preserved')
        target = exports / name
        temporary = target.with_suffix('.zip.partial')
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED) as handle:
            for i, path in enumerate(files, 1):
                info = zipfile.ZipInfo(path.relative_to(root).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                with path.open('rb') as source, handle.open(info, 'w') as destination:
                    shutil.copyfileobj(source, destination, length=1024 * 1024)
                if i % 1000 == 0:
                    print(f'package {folder}: {i}/{len(files)} files', flush=True)
        temporary.replace(target)
        result[folder] = {'path': str(target), 'sha256': file_sha256(target), 'size_bytes': target.stat().st_size}
    atomic_json(exports / 'packages.json', result)
    return result
