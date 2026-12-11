"""Synthetic source-pool, resume, QA and delivery checks for A's notebook."""
import hashlib
import json
from pathlib import Path
import tarfile
import zipfile

import pytest

from alpr.data.audit import image_files
from alpr.data.delivery import package_handoff, qa_status, save_reviews, verify_bundle
from alpr.data.prepare import prepare_data
from alpr.data.source_pool import build_source_pool, sha256_file
from alpr.data.workflow import prepare_or_resume
from test_data_a import make_synthetic_source

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(name='tmp_path')
def short_workflow_path(tmp_path_factory):
    # CCPD annotation basenames are long; keep Windows fixtures below MAX_PATH.
    return tmp_path_factory.mktemp('a')


def archive_source(tmp_path, kind='zip', count=25):
    source = make_synthetic_source(tmp_path, count)
    archive = tmp_path / f'CCPD2019.{kind}'
    if kind == 'zip':
        with zipfile.ZipFile(archive, 'w') as handle:
            handle.writestr('ccpd_blur/readme.txt', 'not Base')
            for path in source.iterdir():
                handle.write(path, arcname=f'CCPD2019/ccpd_base/{path.name}')
    else:
        with tarfile.open(archive, 'w:xz') as handle:
            for path in source.iterdir():
                handle.add(path, arcname=f'CCPD2019/ccpd_base/{path.name}')
    return archive


@pytest.mark.parametrize('kind', ['zip', 'tar.xz'])
def test_bounded_pool_is_deterministic_and_hashes_exact_archive(tmp_path, kind):
    archive = archive_source(tmp_path, kind)
    work = tmp_path / 'pool'
    result = build_source_pool(archive, work, pool_size=12, headroom_bytes=0)
    assert result['archive_traversal_complete'] and result['base_images_seen'] == 25
    assert result['archive_sha256'] == sha256_file(archive)
    assert len(image_files(work / 'ccpd_base')) == result['pool_size'] == 12
    names = [f'CCPD2019/ccpd_base/{p.name}' for p in (tmp_path / 'ccpd_base').iterdir()]
    expected = sorted(names, key=lambda name: hashlib.sha256(('42\n' + name).encode()).hexdigest())[:12]
    assert {r['source_member'] for r in result['inventory']} == set(expected)
    assert build_source_pool(archive, work, pool_size=12, headroom_bytes=0) == result
    with pytest.raises(ValueError, match='configuration changed'):
        build_source_pool(archive, work, pool_size=13, headroom_bytes=0)


def test_interrupted_compressed_scan_resumes_same_selection(tmp_path):
    archive = archive_source(tmp_path, 'tar.xz')
    work = tmp_path / 'resumed-pool'
    with pytest.raises(InterruptedError):
        build_source_pool(archive, work, pool_size=10, headroom_bytes=0,
                          checkpoint_every=2, interrupt_after=7)
    checkpoint = json.loads((work / 'selection-state.json').read_text(encoding='utf-8'))
    assert checkpoint['members_scanned'] == 7 and not checkpoint['complete']
    resumed = build_source_pool(archive, work, pool_size=10, headroom_bytes=0)
    fresh = build_source_pool(archive, tmp_path / 'fresh-pool', pool_size=10, headroom_bytes=0)
    assert resumed['inventory'] == fresh['inventory']
    assert resumed['archive_sha256'] == fresh['archive_sha256']


def test_cached_pool_rejects_tampered_image(tmp_path):
    archive = archive_source(tmp_path)
    work = tmp_path / 'pool'
    result = build_source_pool(archive, work, pool_size=8, headroom_bytes=0)
    (work / result['inventory'][0]['path']).write_bytes(b'changed')
    with pytest.raises(ValueError, match='missing or changed'):
        build_source_pool(archive, work, pool_size=8, headroom_bytes=0)


def test_cleanup_interruption_keeps_final_selection_checkpoint(tmp_path, monkeypatch):
    archive = archive_source(tmp_path, count=25)
    work = tmp_path / 'pool'
    original = Path.unlink
    calls = []
    def interrupted_unlink(path, *args, **kwargs):
        if path.is_relative_to(work / 'ccpd_base'):
            calls.append(path)
            raise InterruptedError('cleanup interrupted')
        return original(path, *args, **kwargs)
    with monkeypatch.context() as context:
        context.setattr(Path, 'unlink', interrupted_unlink)
        with pytest.raises(InterruptedError, match='cleanup interrupted'):
            build_source_pool(archive, work, pool_size=8, headroom_bytes=0)
    assert calls
    checkpoint = json.loads((work / 'selection-state.json').read_text(encoding='utf-8'))
    assert checkpoint['members_scanned'] == 26 and len(checkpoint['selected']) == 8
    result = build_source_pool(archive, work, pool_size=8, headroom_bytes=0)
    assert len(result['inventory']) == len(image_files(work / 'ccpd_base')) == 8


def test_prepare_resume_pins_ids_and_preserves_manual_review(tmp_path):
    source = make_synthetic_source(tmp_path)
    output = tmp_path / 'release'
    kwargs = dict(source=source, output=output, contract_path=ROOT / 'docs/plan/data-contract.json',
                  quotas={'train': 8, 'dev': 3, 'test': 3}, pool_size=18,
                  preview=True, source_reference='test-source', source_version='v1')
    prepare_data(**kwargs)
    before = (output / 'split-manifest.json').read_bytes()
    rows = json.loads((output / 'qa-review.json').read_text(encoding='utf-8'))
    row = rows[0]
    save_reviews(output, [{'sample_id': row['sample_id'], 'observed_text': row['expected_text'],
                           'bbox_correct': True}], reviewer='Synthetic fixture reviewer')
    prepare_data(**kwargs, resume=True)
    assert (output / 'split-manifest.json').read_bytes() == before
    assert qa_status(output)['reviewed_pass'] == 1
    assert not qa_status(output)['pass']
    verified = verify_bundle(output, ROOT / 'docs/plan/data-contract.json')
    assert verified['status'] == 'PASS' and verified['smoke_N'] == 8
    result = prepare_or_resume(source, output, ROOT / 'docs/plan/data-contract.json',
                               {'train': 8, 'dev': 3, 'test': 3}, 18,
                               'test-source', 'v1', {}, preview=True)
    assert result['status'] == 'PREVIEW'


def test_empty_observed_text_cannot_sign_off_qa(tmp_path):
    source = make_synthetic_source(tmp_path)
    output = tmp_path / 'release'
    prepare_data(source, output, ROOT / 'docs/plan/data-contract.json',
                 {'train': 8, 'dev': 3, 'test': 3}, pool_size=18, preview=True)
    row = json.loads((output / 'qa-review.json').read_text(encoding='utf-8'))[0]
    with pytest.raises(ValueError, match='observed plate text'):
        save_reviews(output, [{'sample_id': row['sample_id'], 'bbox_correct': True}], 'Reviewer')
    with pytest.raises(ValueError, match='QA100'):
        package_handoff(output, tmp_path / 'exports', {'ready_for_recipient_smoke': False})


def test_validation_rejects_modified_yolo_label(tmp_path):
    source = make_synthetic_source(tmp_path)
    output = tmp_path / 'release'
    prepare_data(source, output, ROOT / 'docs/plan/data-contract.json',
                 {'train': 8, 'dev': 3, 'test': 3}, pool_size=18, preview=True)
    next((output / 'train-dev/labels/train').glob('*.txt')).write_text('0 0 0 1 1\n')
    with pytest.raises(ValueError, match='artifact mismatch'):
        verify_bundle(output, ROOT / 'docs/plan/data-contract.json')


def test_packages_keep_test_in_a_separate_zip(tmp_path):
    output = tmp_path / 'release'
    for folder, name in [('train-dev', 'train.txt'), ('test-private', 'test.txt')]:
        (output / folder).mkdir(parents=True)
        (output / folder / name).write_text(folder)
    result = package_handoff(output, tmp_path / 'exports', {'ready_for_recipient_smoke': True})
    with zipfile.ZipFile(result['train-dev']['path']) as handle:
        assert handle.namelist() == ['train.txt']
    with zipfile.ZipFile(result['test-private']['path']) as handle:
        assert handle.namelist() == ['test.txt']
    import os
    os.utime(output / 'train-dev/train.txt', (1000000000, 1000000000))
    repeated = package_handoff(output, tmp_path / 'exports', {'ready_for_recipient_smoke': True})
    assert repeated['train-dev']['sha256'] == result['train-dev']['sha256']
