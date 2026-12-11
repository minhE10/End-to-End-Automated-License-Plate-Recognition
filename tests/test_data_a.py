"""Synthetic acceptance fixtures; never presented as real CCPD QA or benchmarks."""
from copy import deepcopy
import json
from pathlib import Path
import tarfile
import zipfile

import numpy as np
from PIL import Image
import pytest

from alpr.data.audit import inspect_source
from alpr.data.archive_preview import iter_base_images
from alpr.data.ccpd import AnnotationError, parse_filename, yolo_box
from alpr.data.charset import charset_record, encode_text, validate_ctc_target
from alpr.data.prepare import file_sha256, prepare_data
from alpr.data.loading import load_pixels, read_samples, resolve_file
from alpr.data.preprocessing import crop_rgb, pixel_sha256, preprocess_crop
from alpr.data.splitting import HammingIndex, assign_groups, group_split, leakage_report
from alpr.evaluation.metrics import edit_distance, iou, text_metrics

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = '025-95_113-154&383_386&473-386&473_177&454_154&383_363&402-0_0_22_27_27_33_16-37-15.jpg'


def test_official_filename_fixture():
    result = parse_filename(OFFICIAL, 720, 1160)
    assert result['plate_text_nfc'] == '\u7696AY339S'
    assert result['bbox_xyxy'] == [154, 383, 386, 473]
    assert result['corners_rb_lb_lt_rt'][0] == [386, 473]


@pytest.mark.parametrize('transform,reason', [
    (lambda s: 'invalid.jpg', 'filename_fields'),
    (lambda s: s.replace('0_0_22_27_27_33_16', '999_0_22_27_27_33_16'), 'character_index'),
    (lambda s: s.replace('0_0_22_27_27_33_16', '0_0_22_27_27_33_34'), 'sentinel_annotation'),
    (lambda s: s.replace('0_0_22_27_27_33_16', '0_0_22_27_27_33_16_1'), 'unsupported_length'),
    (lambda s: s.replace('154&383_386&473', '386&383_154&473'), 'bbox_bounds'),
    (lambda s: s.replace('154&383_386&473', '154&383_9999&473'), 'bbox_bounds'),
    (lambda s: s.replace('386&473_177&454_154&383_363&402', '386&473_154&383_177&454_363&402'), 'corners_invalid_polygon'),
    (lambda s: s.replace('386&473_177&454_154&383_363&402', '9999&473_177&454_154&383_363&402'), 'corners_bounds'),
    (lambda s: s.replace('154&383_386&473', 'x&383_386&473'), 'annotation_format'),
    (lambda s: s.replace('95_113', 'nan_113'), 'metadata_invalid'),
    (lambda s: s.replace('386&473_177&454_154&383_363&402', '386&473_177&454_154&383'), 'corners_format'),
    (lambda s: s.replace('154&383_386&473', '154&383'), 'bbox_format'),
])
def test_bad_annotation_is_quarantined(transform, reason):
    with pytest.raises(AnnotationError) as caught:
        parse_filename(transform(OFFICIAL), 720, 1160)
    assert caught.value.reason == reason


def test_yolo_normalization():
    assert yolo_box([10, 20, 30, 60], 100, 100) == [0.2, 0.4, 0.2, 0.4]
    with pytest.raises(ValueError):
        yolo_box([0, 0, 101, 100], 100, 100)


def test_charset_matches_contract_and_source_zero_is_not_blank():
    expected = json.loads((ROOT / 'docs/plan/templates/charset.example.json').read_text(encoding='utf-8'))
    assert charset_record() == expected
    encoded = encode_text('\u7696AY339S')
    assert encoded[0] == 1 and 0 not in encoded


def test_ctc_lengths_and_blank_targets():
    validate_ctc_target([1, 1, 2], 4)
    with pytest.raises(ValueError):
        validate_ctc_target([1, 1, 2], 3)
    with pytest.raises(ValueError):
        validate_ctc_target([0, 1], 40)


def test_pixel_hash_excludes_filename_and_encoding(tmp_path):
    pixels = np.full((4, 6, 3), 123, dtype=np.uint8)
    for name in ['first.png', 'renamed.bmp']:
        Image.fromarray(pixels).save(tmp_path / name)
    with Image.open(tmp_path / 'first.png') as a, Image.open(tmp_path / 'renamed.bmp') as b:
        assert pixel_sha256(np.asarray(a)) == pixel_sha256(np.asarray(b))
    assert pixel_sha256(pixels) != pixel_sha256(pixels.reshape(6, 4, 3))
    pixels[0, 0, 0] += 1
    assert pixel_sha256(pixels) != pixel_sha256(np.full((4, 6, 3), 123, dtype=np.uint8))


def test_crop_rounding_clamping_and_errors():
    pixels = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    assert np.array_equal(crop_rgb(pixels, [-0.5, 0.5, 2.2, 3.1]), pixels[0:4, 0:3])
    for box in [[4, 1, 2, 3], [5, 0, 6, 2], [0, 0, float('nan'), 3]]:
        with pytest.raises(ValueError):
            crop_rgb(pixels, box)


def test_preprocessing_padding_shape_and_range():
    result = preprocess_crop(np.zeros((32, 16, 3), dtype=np.uint8))
    assert result.shape == (1, 32, 160) and result.dtype == np.float32
    assert np.all(result[:, :, :16] == -1)
    assert np.allclose(result[:, :, 16:], 127 / 127.5 - 1)
    wide = preprocess_crop(np.full((10, 100, 3), 255, dtype=np.uint8))
    assert np.all(wide == 1)
    with pytest.raises(ValueError):
        preprocess_crop(np.zeros((3, 3), dtype=np.uint8))


def test_preprocessing_rgb_luminance():
    result = preprocess_crop(np.full((32, 160, 3), [255, 0, 0], dtype=np.uint8))
    assert np.allclose(result, 76 / 127.5 - 1)


def test_hamming_index_matches_brute_force():
    generator = np.random.default_rng(42)
    hashes = [int(x) for x in generator.integers(0, 2**32, size=100, dtype=np.uint64)]
    index = HammingIndex()
    for i, value in enumerate(hashes):
        index.add(value, i)
    for value in hashes[:10]:
        assert sorted(index.neighbors(value, 10)) == [i for i, h in enumerate(hashes) if (h ^ value).bit_count() <= 10]


def fake_record(i, image_hash=None, text=None, phash=None):
    return {'sample_id': str(i), 'image_sha256': image_hash or f'hash-{i}',
            'pixel_sha256': f'pixel-{i}', 'annotation': {
                'plate_text_nfc': text or f'plate-{i}', 'source_locator': f'file-{i}'},
            'phash_image': phash if phash is not None else i,
            'phash_crop': phash if phash is not None else i}


def test_transitive_near_duplicate_groups():
    # Hamming chain 0 -> 15 -> 255: endpoints exceed radius but must share a component.
    records = [fake_record(i, phash=value) for i, value in enumerate([0, 15, 255])]
    assign_groups(records, radius=4)
    assert len({r['dedup_group_id'] for r in records}) == 1


def test_same_text_and_exact_hash_grouping():
    records = [fake_record(0, text='same', phash=0),
               fake_record(1, text='same', image_hash='linked', phash=2**64 - 1),
               fake_record(2, image_hash='linked', phash=int('aa' * 8, 16))]
    assign_groups(records, radius=0)
    assert len({r['dedup_group_id'] for r in records}) == 1


def test_group_split_determinism_and_no_overlap():
    records = [dict(fake_record(i), dedup_group_id=f'group-{i // 2}') for i in range(20)]
    quotas = {'train': 4, 'dev': 2, 'test': 2}
    a, b = group_split(deepcopy(records), quotas), group_split(deepcopy(records), quotas)
    assert {k: [r['sample_id'] for r in v] for k, v in a.items()} == {k: [r['sample_id'] for r in v] for k, v in b.items()}
    assert leakage_report(a)['pass']
    with pytest.raises(ValueError):
        group_split(records, {'train': 20, 'dev': 2, 'test': 2})


def test_leakage_report_catches_text_overlap():
    splits = {s: [dict(fake_record(i), dedup_group_id=f'group-{i}')] for i, s in enumerate(['train', 'dev', 'test'])}
    splits['dev'][0]['annotation']['plate_text_nfc'] = 'plate-0'
    assert not leakage_report(splits)['pass']


def test_text_metrics_use_micro_denominator_and_keep_failures():
    result = text_metrics([('ADC', 'ABC'), ('', 'AA')])
    assert result['edits'] == 3 and result['gt_characters'] == 5 and result['cer_micro'] == 0.6
    assert edit_distance('e\u0301', '\u00e9') == 0
    assert text_metrics([])['cer_micro'] is None
    assert text_metrics([('AAAA', 'A')])['cer_micro'] == 3
    assert text_metrics([('', 'A')])['exact_accuracy'] == 0


def test_iou_half_open():
    assert iou([0, 0, 2, 2], [0, 0, 2, 2]) == 1
    assert iou([0, 0, 2, 2], [2, 0, 4, 2]) == 0
    assert iou([0, 0, 2, 2], [1, 0, 3, 2]) == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        iou([0, 0, 0, 2], [0, 0, 2, 2])


def make_synthetic_source(root, count=18):
    source = root / 'ccpd_base'
    source.mkdir()
    rng = np.random.default_rng(7)
    for i in range(count):
        plate = '0_0_' + '_'.join(str(24 + int(n)) for n in f'{i:05d}')
        name = f'1-1_1-2&2_38&18-38&18_2&18_2&2_38&2-{plate}-30-10.jpg'
        Image.fromarray(rng.integers(0, 256, size=(20, 40, 3), dtype=np.uint8)).save(source / name)
    return source


def test_audit_source_and_corrupt_image(tmp_path):
    source = make_synthetic_source(tmp_path, 4)
    (source / 'corrupt.jpg').write_bytes(b'not an image')
    report = inspect_source(source, tmp_path / 'audit', 20)
    assert report['total_images'] == 5 and report['valid_annotations'] == 4
    assert report['invalid_reasons']['image_decode_or_dimensions'] == 1
    assert report['upstream_byte_identity'] == 'NOT_VERIFIED'


@pytest.mark.parametrize('suffix', ['zip', 'tar', 'tar.xz'])
def test_archive_only_mount_produces_previews_without_extraction(tmp_path, suffix):
    source = make_synthetic_source(tmp_path, 4)
    mount = tmp_path / 'mounted'
    mount.mkdir()
    archive = mount / f'CCPD2019.{suffix}'
    if suffix == 'zip':
        with zipfile.ZipFile(archive, 'w') as handle:
            for path in source.iterdir():
                handle.write(path, arcname=f'CCPD2019/ccpd_base/{path.name}')
    else:
        with tarfile.open(archive, 'w:xz' if suffix == 'tar.xz' else 'w') as handle:
            for path in source.iterdir():
                handle.add(path, arcname=f'CCPD2019/ccpd_base/{path.name}')
    report = inspect_source(mount, tmp_path / 'audit-archive', sample_size=2)
    assert report['status'] == 'ARCHIVE_SAMPLE'
    assert report['extracted_images'] == 0 and report['total_images'] is None
    assert report['sample_N'] == report['valid_annotations'] == 2
    assert len(report['preview_files']) == 2 and report['sample_seed'] is None
    assert report['filename_format_sample_pass']
    assert not (mount / 'CCPD2019').exists()
    assert len(list(mount.iterdir())) == 1


def test_archive_scan_limit_and_base_filter(tmp_path):
    source = make_synthetic_source(tmp_path, 1)
    path = next(source.iterdir())
    archive = tmp_path / 'source.zip'
    with zipfile.ZipFile(archive, 'w') as handle:
        handle.write(path, arcname=f'ccpd_blur/{path.name}')
        handle.write(path, arcname=f'ccpd_base/{path.name}')
    diagnostic = {}
    assert list(iter_base_images(archive, diagnostic, max_members=1)) == []
    assert diagnostic['stopped_at_limit']
    assert len(list(iter_base_images(archive, {}, max_members=2))) == 1


@pytest.mark.parametrize('kind', ['zip', 'tar.xz'])
def test_base_after_5000_members_is_found_by_default(tmp_path, kind):
    source = make_synthetic_source(tmp_path, 1)
    path = next(source.iterdir())
    mount = tmp_path / 'late-base-mount'
    mount.mkdir()
    archive = mount / f'CCPD2019.{kind}'
    if kind == 'zip':
        with zipfile.ZipFile(archive, 'w') as handle:
            for i in range(5001):
                handle.writestr(f'ccpd_blur/metadata-{i}.txt', '')
            handle.write(path, arcname=f'CCPD2019/ccpd_base/{path.name}')
    else:
        with tarfile.open(archive, 'w:xz') as handle:
            for i in range(5001):
                handle.addfile(tarfile.TarInfo(f'ccpd_blur/metadata-{i}.txt'))
            handle.add(path, arcname=f'CCPD2019/ccpd_base/{path.name}')
    limited = inspect_source(mount, tmp_path / 'limited-audit', sample_size=1, max_archive_members=5000)
    assert limited['status'] == 'ARCHIVE_SCAN_LIMIT_REACHED'
    assert limited['sample_N'] == 0 and limited['archive_scan'][0]['stopped_at_limit']
    assert not limited['archive_scan'][0]['scan_complete']
    result = inspect_source(mount, tmp_path / 'unlimited-audit', sample_size=1)
    assert result['status'] == 'ARCHIVE_SAMPLE' and len(result['preview_files']) == 1
    assert result['archive_scan'][0]['members_scanned'] == 5002
    assert result['archive_scan'][0]['subsets_seen']['ccpd_blur'] == 5001
    assert result['archive_scan'][0]['first_base_member'].endswith(path.name)


def test_fully_scanned_archive_without_base_is_distinct_from_limit(tmp_path):
    source = make_synthetic_source(tmp_path, 1)
    path = next(source.iterdir())
    mount = tmp_path / 'no-base-mount'
    mount.mkdir()
    with zipfile.ZipFile(mount / 'source.zip', 'w') as handle:
        handle.write(path, arcname=f'ccpd_blur/{path.name}')
    result = inspect_source(mount, tmp_path / 'no-base-audit', sample_size=1)
    assert result['status'] == 'NO_BASE_IMAGES_IN_ARCHIVE'
    assert result['archive_scan'][0]['scan_complete']
    assert result['archive_scan'][0]['subsets_seen'] == {'ccpd_blur': 1}


def test_empty_mount_reports_actionable_diagnostics(tmp_path):
    mount = tmp_path / 'empty-source'
    mount.mkdir()
    (mount / 'README.txt').write_text('No images here', encoding='utf-8')
    report = inspect_source(mount, tmp_path / 'empty-audit')
    assert report['status'] == 'NO_IMAGES_FOUND' and report['preview_files'] == []
    assert report['source_file_examples'] == ['README.txt']
    assert 'mount' in report['next_action']


def test_failed_rerun_does_not_report_stale_previews(tmp_path):
    source = make_synthetic_source(tmp_path, 1)
    output = tmp_path / 'rerun-audit'
    first = inspect_source(source, output)
    assert first['preview_files']
    next(source.iterdir()).write_bytes(b'broken image')
    second = inspect_source(source, output)
    assert second['preview_files'] == [] and second['valid_annotations'] == 0
    assert 'invalid_reasons' in second['next_action']


def test_corrupt_archive_is_reported_without_empty_success(tmp_path):
    mount = tmp_path / 'corrupt-archive'
    mount.mkdir()
    (mount / 'CCPD2019.zip').write_bytes(b'broken zip')
    report = inspect_source(mount, tmp_path / 'corrupt-archive-audit')
    assert report['preview_files'] == [] and not report['filename_format_sample_pass']
    assert report['archive_scan'][0]['error']


def test_prepare_end_to_end_private_test_and_schema(tmp_path):
    source = make_synthetic_source(tmp_path)
    output = tmp_path / 'prepared'
    result = prepare_data(source, output, ROOT / 'docs/plan/data-contract.json',
                          {'train': 8, 'dev': 3, 'test': 3}, pool_size=18, preview=True)
    assert result['status'] == 'PREVIEW' and result['G1'] != 'PASS'
    assert result['schema_validation'] == 'PASS' and result['leakage_pass']
    assert not (output / 'train-dev/images/test').exists()
    assert not (output / 'train-dev/annotations/test-samples.jsonl').exists()
    assert (output / 'test-private/annotations/test-samples.jsonl').exists()
    crops = [json.loads(line) for line in (output / 'train-dev/annotations/train-crops.jsonl').read_text(encoding='utf-8').splitlines()]
    samples = [json.loads(line) for line in (output / 'train-dev/annotations/train-samples.jsonl').read_text(encoding='utf-8').splitlines()]
    by_id = {s['sample_id']: s for s in samples}
    for crop in crops:
        assert crop['split'] == by_id[crop['sample_id']]['split'] == 'train'
        assert file_sha256(output / 'train-dev' / crop['path']) == crop['sha256']
    manifest = json.loads((output / 'data-manifest.json').read_text(encoding='utf-8'))
    assert file_sha256(output / 'source-manifest.json') == manifest['source_manifest_sha256']
    for item in manifest['inventory']:
        assert file_sha256(output / item['path']) == item['sha256']
    assert all(r['bbox_correct'] is None for r in json.loads((output / 'qa-review.json').read_text(encoding='utf-8')))
    bundle = output / 'train-dev'
    loaded = read_samples(bundle, 'train')
    assert load_pixels(bundle, loaded[0]).shape == (20, 40, 3)
    with pytest.raises(ValueError):
        resolve_file(bundle, '../test-private/charset.json')
    with pytest.raises(ValueError):
        resolve_file(bundle, 'C:/private.jpg')
    (bundle / loaded[0]['runtime_image_path']).write_bytes(b'tampered')
    with pytest.raises(ValueError, match='hash mismatch'):
        load_pixels(bundle, loaded[0])
    with pytest.raises(ValueError, match='already exists'):
        prepare_data(source, output, ROOT / 'docs/plan/data-contract.json', {'train': 8, 'dev': 3, 'test': 3}, preview=True)


def test_minimum_and_nested_output_guard(tmp_path):
    source = make_synthetic_source(tmp_path, 3)
    with pytest.raises(ValueError, match='below minimum'):
        prepare_data(source, tmp_path / 'out', ROOT / 'docs/plan/data-contract.json', {'train': 1, 'dev': 1, 'test': 1})
    with pytest.raises(ValueError, match='non-nested'):
        prepare_data(source, source / 'out', ROOT / 'docs/plan/data-contract.json', {'train': 1, 'dev': 1, 'test': 1}, preview=True)
