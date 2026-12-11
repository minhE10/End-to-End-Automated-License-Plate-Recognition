"""Receiver-facing byte checks must reject changed data and unsafe ZIP entries."""
import hashlib
import json
from pathlib import Path
import runpy
import zipfile

import pytest

from alpr.data.delivery import make_consumer_files, package_handoff
from alpr.data.prepare import prepare_data, file_sha256
from test_data_a import make_synthetic_source

ROOT = Path(__file__).resolve().parents[1]
VERIFY = runpy.run_path(str(ROOT / 'scripts/verify_handoff_packages.py'))


@pytest.fixture
def delivery(tmp_path_factory):
    work = tmp_path_factory.mktemp('hv')
    source = make_synthetic_source(work)
    output = work / 'bundle'
    prepare_data(source, output, ROOT / 'docs/plan/data-contract.json',
                 {'train':8,'dev':3,'test':3}, pool_size=18, preview=True)
    make_consumer_files(output, ROOT, 'synthetic-fixture')
    packages = package_handoff(output, work / 'exports', {'ready_for_recipient_smoke':True})
    (output / 'packages.json').write_text(json.dumps(packages), encoding='utf-8')
    (output / 'handoff-status.json').write_text(json.dumps({'automated':{
        'data_manifest_sha256':file_sha256(output / 'data-manifest.json')}}), encoding='utf-8')
    evidence = work / 'evidence.zip'
    with zipfile.ZipFile(evidence, 'w') as archive:
        for name in ['packages.json','data-manifest.json','split-manifest.json','handoff-status.json']:
            archive.write(output / name, arcname=name)
    return work, packages, evidence


def test_verify_packages_reads_all_artifacts_and_keeps_recipient_pending(delivery):
    _, packages, evidence = delivery
    result = VERIFY['verify_delivery'](packages['train-dev']['path'], packages['test-private']['path'], evidence)
    assert result['status'] == 'PASS' and result['counts'] == {'train':8,'dev':3,'test':3}
    assert result['recipient_confirmed'] is False and result['G1'] != 'PASS'
    assert result['sample_loading']['train']['ocr_numpy_batch_shape'] == [8,1,32,160]


def test_changed_zip_is_rejected_before_sample_loading(delivery):
    work, packages, evidence = delivery
    changed = work / 'changed.zip'
    changed.write_bytes(Path(packages['train-dev']['path']).read_bytes()+b'changed')
    with pytest.raises(ValueError, match='Package checksum'):
        VERIFY['verify_delivery'](changed, packages['test-private']['path'], evidence)


@pytest.mark.parametrize('name', ['../escape.txt','/absolute.txt','folder\\escape.txt'])
def test_unsafe_zip_names_are_rejected(tmp_path, name):
    path = tmp_path / 'unsafe.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr(name, 'fixture')
    if '\\' in name:
        # Windows normalizes names when writing ZIPs; construct the actual raw
        # archive name so this exercises a hostile input rather than the writer.
        path.write_bytes(path.read_bytes().replace(name.replace('\\','/').encode(), name.encode()))
    with zipfile.ZipFile(path) as archive, pytest.raises(ValueError, match='Unsafe'):
        VERIFY['members'](archive)
