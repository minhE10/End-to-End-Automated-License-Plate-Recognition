"""Inspect a mounted CCPD mirror without downloading or modifying the source."""
from __future__ import annotations

from collections import Counter
import io
from itertools import islice
import json
from pathlib import Path
import random
import tarfile
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from .ccpd import AnnotationError, parse_filename
from .archive_preview import archive_files, iter_base_images

SUBSETS = ('ccpd_base', 'ccpd_db', 'ccpd_blur', 'ccpd_fn', 'ccpd_rotate',
           'ccpd_tilt', 'ccpd_challenge', 'ccpd_weather', 'ccpd_np', 'ccpd_green')
TOOL_VERSION = 'ccpd-source-audit-v4'


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def image_files(root: Path) -> list[Path]:
    return sorted((p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'}),
                  key=lambda p: p.relative_to(root).as_posix())


def inspect_source(source: Path, output: Path, sample_size: int = 200,
                   source_reference: str | None = None,
                   max_archive_members: int | None = None) -> dict:
    """Sampling certifies format compatibility only, never byte identity with upstream."""
    source, output = source.resolve(), output.resolve()
    if not source.is_dir() or sample_size < 1:
        raise ValueError('source directory and positive sample_size required')
    if max_archive_members is not None and max_archive_members < 1:
        raise ValueError('max_archive_members must be positive or None')
    if output == source or source in output.parents or output in source.parents:
        raise ValueError('audit output must be separate from source')
    paths = image_files(source)
    counts = Counter()
    base = []
    for path in paths:
        relative = path.relative_to(source)
        subset = next((part.lower() for part in relative.parts[:-1] if part.lower() in SUBSETS), None)
        if subset is None and source.name.lower() in SUBSETS:
            subset = source.name.lower()
        counts[subset or 'unclassified'] += 1
        if subset == 'ccpd_base':
            base.append(path)
    # Flat mirrors can be audited for syntax, but their subset identity stays unverified.
    candidates = base or paths
    sampled = random.Random(42).sample(candidates, min(sample_size, len(candidates)))
    archives = archive_files(source) if not paths else []
    results, errors, dimensions = [], Counter(), Counter()
    output.mkdir(parents=True, exist_ok=True)
    preview_files = []
    archive_diagnostics = []

    def image_inputs():
        if paths:
            for path in sampled:
                yield path.relative_to(source).as_posix(), path
        else:
            count = 0
            for archive in archives:
                diagnostic = {'archive': archive.relative_to(source).as_posix()}
                archive_diagnostics.append(diagnostic)
                print(f'Reading Base previews from {archive.name} (no extraction)...', flush=True)
                members = iter_base_images(archive, diagnostic, max_members=max_archive_members)
                try:
                    for name, contents in members:
                        yield f'{archive.relative_to(source).as_posix()}::{name}', io.BytesIO(contents)
                        count += 1
                        if count >= sample_size:
                            return
                except (OSError, tarfile.TarError, zipfile.BadZipFile, RuntimeError) as exc:
                    diagnostic['error'] = str(exc)
                finally:
                    members.close()

    for i, (locator, image_input) in enumerate(image_inputs()):
        item = {'source_locator': locator}
        try:
            with Image.open(image_input) as image:
                rgb = image.convert('RGB')
                width, height = rgb.size
                pixels = np.asarray(rgb)
            filename = locator.split('::')[-1].replace('\\', '/').rsplit('/', 1)[-1]
            annotation = parse_filename(filename, width, height)
            dimensions[f'{width}x{height}'] += 1
            item.update(status='valid', width=width, height=height,
                        annotation=annotation)
            if len(preview_files) < 20:
                preview = Image.fromarray(pixels)
                draw = ImageDraw.Draw(preview)
                draw.rectangle(annotation['bbox_xyxy'], outline='red', width=3)
                # Text is in the sidecar JSON; default Pillow fonts need not support CJK.
                draw.text((5, 5), f'audit-{i:03d}', fill='red')
                preview.thumbnail((800, 800))
                preview_name = f'audit-{i:03d}.png'
                preview.save(output / preview_name)
                preview_files.append(preview_name)
        except (AnnotationError, OSError, ValueError, Image.DecompressionBombError) as exc:
            reason = exc.reason if isinstance(exc, AnnotationError) else 'image_decode_or_dimensions'
            errors[reason] += 1
            item.update(status='invalid', reason=reason)
        results.append(item)
    report = {
        'tool_version': TOOL_VERSION,
        'source_root': str(source),
        'source_reference': source_reference,
        'upstream_reference': 'https://github.com/detectRecog/CCPD',
        'total_images': len(paths) if paths or not archives else None,
        'extracted_images': len(paths), 'subset_counts': dict(counts),
        'base_folder_identified': bool(base), 'sample_seed': 42,
        'sample_scope': 'ccpd_base' if base else 'unclassified mirror; do not prepare until identity confirmed',
        'sample_N': len(results), 'valid_annotations': len(results) - sum(errors.values()),
        'invalid_reasons': dict(errors), 'sample_dimensions': dict(dimensions),
        'filename_format_sample_pass': bool(results) and not errors,
        'preview_files': preview_files,
        'archives': [{'path': p.relative_to(source).as_posix(), 'size_bytes': p.stat().st_size} for p in archives],
        'archive_scan': archive_diagnostics,
        'upstream_byte_identity': 'NOT_VERIFIED',
        'original_archive_hash': None,
        'limitations': [
            'Sample compatibility is not a full-image audit or proof of identical upstream bytes.',
            'Subset completeness, license/provenance and Kaggle version need confirmation.',
            'Visual text/bbox review is manual; this script never marks G1 PASS.',
        ],
        'samples': results,
    }
    if archives:
        if results:
            status = 'ARCHIVE_SAMPLE'
        elif any('error' in diagnostic for diagnostic in archive_diagnostics):
            status = 'ARCHIVE_READ_ERROR'
        elif any(diagnostic['stopped_at_limit'] for diagnostic in archive_diagnostics):
            status = 'ARCHIVE_SCAN_LIMIT_REACHED'
        else:
            status = 'NO_BASE_IMAGES_IN_ARCHIVE'
        report.update(sample_seed=None, sample_scope='first ccpd_base archive images; bounded sample size, nonrandom',
                      status=status)
        report['limitations'].append('Archive sampling does not count all images or certify subset completeness; source is not extracted for prepare-data.')
    else:
        report['status'] = 'IMAGE_SAMPLE' if results else 'NO_IMAGES_FOUND'
    if not preview_files:
        report['next_action'] = ('Images were found but none passed decoding/annotation checks; inspect invalid_reasons and samples.'
                                 if results else 'Check archive_scan, mount and member paths. No preview was generated.'
                                 if archives else 'List mounted files: images may be compressed, the mount may be wrong, or the source may be empty.')
        report['source_file_examples'] = [p.relative_to(source).as_posix()
                                          for p in islice((p for p in source.rglob('*') if p.is_file()), 20)]
        if report['status'] == 'ARCHIVE_SCAN_LIMIT_REACHED':
            report['next_action'] = ('Prefix scan limit reached before any Base sample. This does not prove Base is absent. '
                                     'Rerun with max_archive_members=None; inspect archive_scan.subsets_seen for progress.')
        elif report['status'] == 'NO_BASE_IMAGES_IN_ARCHIVE':
            report['next_action'] = ('Full archive traversal found no image under an exact ccpd_base path component. '
                                     'Inspect archive_scan.member_path_examples and subsets_seen; confirm source layout before changing filters.')
    write_json(output / 'source-audit.json', report)
    return report
