"""Regression tests for the B (detector) review points: contract-valid manifest/crops, pinned dev
coverage, checkpoint/model checks. Fake models/bundles only: these are NOT inference logs of the real model."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from alpr.detection.contract import (ContractError, artifact_record, build_model_manifest, validate_record)
from alpr.detection.dataset import SplitMismatchError, read_pinned_samples
from alpr.detection.detector import CheckpointError, YoloDetector, file_sha256
from alpr.detection.runner import run_evaluate, run_export_crops
from alpr.interfaces import RuntimeImage

REPO = Path(__file__).resolve().parents[1]
H = 'a' * 64


# ---------- fakes ----------
class FakeTensor:
    def __init__(self, array):
        self.array = np.asarray(array)

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = FakeTensor(xyxy), FakeTensor(conf), FakeTensor(cls)

    def __len__(self):
        return len(self.conf.array)


class FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class FakeModel:
    def __init__(self, task='detect', names=None, xyxy=(), conf=(), cls=()):
        self.task = task
        self.names = {0: 'plate'} if names is None else names
        self._boxes = FakeBoxes(np.array(xyxy, dtype=float).reshape(-1, 4), conf, cls)

    def predict(self, *args, **kwargs):
        return [FakeResult(self._boxes)]


def checkpoint(tmp_path, data=b'fake-checkpoint'):
    path = tmp_path / 'best.pt'
    path.write_bytes(data)
    return path, hashlib.sha256(data).hexdigest()


def pixels(h=20, w=40):
    return np.zeros((h, w, 3), dtype=np.uint8)


# ---------- checkpoint / model checks (review point 4) ----------
def test_hash_mismatch_rejected_before_load(tmp_path):
    path, _ = checkpoint(tmp_path)

    def loader(_):
        raise AssertionError('checkpoint must not be deserialized when the hash is wrong')

    with pytest.raises(CheckpointError, match='sha256 mismatch'):
        YoloDetector(path, expected_sha256='b' * 64, model_loader=loader)


def test_multiclass_model_rejected(tmp_path):
    path, digest = checkpoint(tmp_path)
    with pytest.raises(CheckpointError, match='classes'):
        YoloDetector(path, digest, model_loader=lambda _: FakeModel(names={0: 'person', 1: 'bicycle'}))


def test_wrong_task_rejected(tmp_path):
    path, digest = checkpoint(tmp_path)
    with pytest.raises(CheckpointError, match='task'):
        YoloDetector(path, digest, model_loader=lambda _: FakeModel(task='classify'))


def test_missing_checkpoint_rejected(tmp_path):
    with pytest.raises(CheckpointError, match='not found'):
        YoloDetector(tmp_path / 'nope.pt', 'a' * 64, model_loader=lambda _: FakeModel())


def test_non_plate_class_boxes_never_become_plate(tmp_path):
    path, digest = checkpoint(tmp_path)
    model = FakeModel(xyxy=[[1, 1, 10, 10], [2, 2, 12, 12]], conf=[0.9, 0.8], cls=[1, 0])
    dets = YoloDetector(path, digest, model_loader=lambda _: model).detect(RuntimeImage('s1', pixels()))
    assert [d['score'] for d in dets] == [0.8] and all(d['class_id'] == 0 for d in dets)


def test_detect_clamps_to_image_and_handles_empty(tmp_path):
    path, digest = checkpoint(tmp_path)
    model = FakeModel(xyxy=[[-5, -5, 100, 100], [30, 5, 30, 9]], conf=[0.9, 0.9], cls=[0, 0])
    det = YoloDetector(path, digest, model_loader=lambda _: model)
    dets = det.detect(RuntimeImage('s1', pixels(20, 40)))
    assert len(dets) == 1 and dets[0]['bbox_xyxy'] == [0.0, 0.0, 40.0, 20.0]  # degenerate box dropped
    empty = YoloDetector(path, digest, model_loader=lambda _: FakeModel())
    assert empty.detect(RuntimeImage('s2', pixels())) == []


# ---------- bundle / pinned dev coverage (review point 3) ----------
def make_bundle(tmp_path, ids=('a1', 'a2', 'a3'), manifest_ids=None):
    root = tmp_path / 'bundle'
    (root / 'images/dev').mkdir(parents=True)
    (root / 'annotations').mkdir()
    rows = []
    for sid in ids:
        Image.fromarray(np.full((20, 40, 3), 90, dtype=np.uint8)).save(root / f'images/dev/{sid}.png')
        rows.append({'sample_id': sid, 'image_id': sid, 'split': 'dev', 'runtime_image_path': f'images/dev/{sid}.png',
                     'image_sha256': hashlib.sha256(sid.encode()).hexdigest(), 'pixel_sha256': H,
                     'annotation': {'bbox_xyxy': [5.0, 5.0, 30.0, 15.0]}})
    (root / 'annotations/dev-samples.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    members = list(ids if manifest_ids is None else manifest_ids)
    split = {'members': {'train': [], 'dev': sorted(members), 'test': []},
             'counts': {'train': 0, 'dev': len(members), 'test': 0}}
    split_path = root / 'split-manifest.json'
    split_path.write_text(json.dumps(split), encoding='utf-8')
    (root / 'bundle-metadata.json').write_text(json.dumps({'split_manifest_sha256': file_sha256(split_path)}),
                                               encoding='utf-8')
    return root


class FakeDetector:
    checkpoint_sha256 = H

    def detect(self, image):
        return [{'sample_id': image.sample_id, 'detection_id': f'{image.sample_id}:d0', 'class_id': 0,
                 'bbox_xyxy': [5.0, 5.0, 30.0, 15.0], 'score': 0.9, 'detector_checkpoint_sha256': H}]


def test_pinned_samples_ok(tmp_path):
    assert len(read_pinned_samples(make_bundle(tmp_path), 'dev')) == 3


def test_truncated_dev_rejected_not_reported_as_full_coverage(tmp_path):
    root = make_bundle(tmp_path, ids=('a1',), manifest_ids=('a1', 'a2', 'a3'))  # 1 sample, manifest says 3
    with pytest.raises(SplitMismatchError, match='expected 3, found 1'):
        read_pinned_samples(root, 'dev')
    with pytest.raises(SplitMismatchError):
        run_evaluate(root, tmp_path / 'out', FakeDetector())
    with pytest.raises(SplitMismatchError):
        run_export_crops(root, tmp_path / 'out2', FakeDetector())


def test_extra_dev_sample_rejected(tmp_path):
    root = make_bundle(tmp_path, ids=('a1', 'a2', 'a3'), manifest_ids=('a1', 'a2'))
    with pytest.raises(SplitMismatchError):
        read_pinned_samples(root, 'dev')


def test_split_manifest_hash_must_match_metadata_and_pin(tmp_path):
    root = make_bundle(tmp_path)
    with pytest.raises(SplitMismatchError, match='pinned'):
        read_pinned_samples(root, 'dev', expected_split_manifest_sha256='c' * 64)
    (root / 'split-manifest.json').write_text(json.dumps({'members': {'dev': []}}), encoding='utf-8')
    with pytest.raises(SplitMismatchError, match='bundle-metadata'):
        read_pinned_samples(root, 'dev')


def test_evaluate_runs_on_full_pinned_dev(tmp_path):
    metrics = run_evaluate(make_bundle(tmp_path), tmp_path / 'out', FakeDetector())
    assert metrics['N_images'] == 3 and metrics['recall'] == 1.0


# ---------- crop JSONL contract (review point 2) ----------
def test_exported_crops_are_ocrcrop_valid_and_score_lives_in_detections(tmp_path):
    out = tmp_path / 'out'
    summary = run_export_crops(make_bundle(tmp_path), out, FakeDetector())
    assert summary['N_crops'] == 3 and summary['coverage'] == 1.0
    crops = [json.loads(line) for line in (out / 'predicted-dev-crops.jsonl').read_text().splitlines()]
    dets = [json.loads(line) for line in (out / 'predicted-dev-top1-detections.jsonl').read_text().splitlines()]
    assert len(crops) == len(dets) == 3
    for crop in crops:
        validate_record('OCRCrop', crop)
        assert 'score' not in crop
        assert crop['crop_kind'] == 'pred_bbox' and crop['plate_text_nfc'] is None
    for det in dets:
        validate_record('DetectionPrediction', det)
    assert {c['crop_id'].split(':')[0] for c in crops} == {d['detection_id'].split(':')[0] for d in dets}


def test_crop_with_extra_field_is_rejected_by_contract():
    crop = {'crop_id': 'x:pred0', 'sample_id': 'x', 'image_id': 'x', 'split': 'dev', 'crop_kind': 'pred_bbox',
            'path': 'p.png', 'sha256': H, 'bbox_xyxy': [0, 0, 1, 1], 'parent_image_sha256': H,
            'preprocess_version': 'v', 'detector_checkpoint_sha256': H, 'plate_text_nfc': None}
    validate_record('OCRCrop', crop)
    with pytest.raises(ContractError, match='score'):
        validate_record('OCRCrop', {**crop, 'score': 0.9})


# ---------- ModelManifest contract (review point 1) ----------
def good_manifest_kwargs():
    return dict(checkpoint_sha256=H, framework_version='8.3.0', config_sha256=H, data_manifest_sha256=H,
                split_manifest_sha256=H, artifacts=[{'path': 'best.pt', 'sha256': H, 'size_bytes': 1, 'role': 'checkpoint'}])


def test_built_manifest_is_valid_and_has_no_extra_fields():
    manifest = build_model_manifest(**good_manifest_kwargs())
    validate_record('ModelManifest', manifest)
    for extra in ('imgsz', 'seed', 'nms_iou', 'pretrained_init', 'runtime_conf', 'checkpoint_size_bytes'):
        assert extra not in manifest
    assert manifest['status'] == 'READY' and manifest['model_kind'] == 'detector' and manifest['created_at']


def test_ready_manifest_missing_hash_or_artifacts_is_rejected():
    with pytest.raises(ContractError):
        build_model_manifest(**{**good_manifest_kwargs(), 'artifacts': []})
    with pytest.raises(ContractError):
        build_model_manifest(**{**good_manifest_kwargs(), 'config_sha256': None})
    manifest = build_model_manifest(**good_manifest_kwargs())
    with pytest.raises(ContractError, match='imgsz'):
        validate_record('ModelManifest', {**manifest, 'imgsz': 640})


def load_driver():
    spec = importlib.util.spec_from_file_location('b_detector_script', REPO / 'scripts' / 'b_detector.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_manifest_cli_writes_contract_valid_manifest(tmp_path, monkeypatch):
    ckpt, ckpt_hash = checkpoint(tmp_path)
    bundle = tmp_path / 'b'
    bundle.mkdir()
    split_path = bundle / 'split-manifest.json'
    split_path.write_text('{"members": {}}', encoding='utf-8')
    split_hash = file_sha256(split_path)
    data_manifest = bundle / 'data-manifest.json'
    data_manifest.write_text(json.dumps({'split_manifest_sha256': split_hash}), encoding='utf-8')
    config = tmp_path / 'cfg.json'
    config.write_text(json.dumps({'detector_checkpoint_sha256': ckpt_hash, 'framework': {'ultralytics': '8.3.0'},
                                  'data': {'split_manifest_sha256': split_hash}}), encoding='utf-8')
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'dev-detection-metrics.json').write_text('{}', encoding='utf-8')
    monkeypatch.setattr(sys, 'argv', ['b', 'manifest', '--checkpoint', str(ckpt), '--bundle', str(bundle),
                                      '--data-manifest', str(data_manifest), '--out-dir', str(out),
                                      '--config', str(config)])
    load_driver().main()
    manifest = json.loads((out / 'detector-model-manifest.json').read_text(encoding='utf-8'))
    validate_record('ModelManifest', manifest)
    assert manifest['checkpoint_sha256'] == ckpt_hash and manifest['config_sha256'] == file_sha256(config)
    paths = {a['path']: a['role'] for a in manifest['artifacts']}
    assert paths['best.pt'] == 'checkpoint' and paths['dev-detection-metrics.json'] == 'evidence'
    for artifact in manifest['artifacts']:
        assert artifact == artifact_record(out, artifact['path'], artifact['role'])  # hashes are of real bytes


def test_manifest_cli_rejects_wrong_checkpoint_hash(tmp_path, monkeypatch):
    ckpt, _ = checkpoint(tmp_path)
    config = tmp_path / 'cfg.json'
    config.write_text(json.dumps({'detector_checkpoint_sha256': 'd' * 64, 'framework': {'ultralytics': '8.3.0'},
                                  'data': {'split_manifest_sha256': H}}), encoding='utf-8')
    monkeypatch.setattr(sys, 'argv', ['b', 'manifest', '--checkpoint', str(ckpt), '--bundle', str(tmp_path),
                                      '--data-manifest', str(config), '--out-dir', str(tmp_path / 'o'),
                                      '--config', str(config)])
    with pytest.raises(SystemExit, match='mismatch'):
        load_driver().main()


def test_manifest_cli_rejects_expected_sha_that_differs_from_config(tmp_path, monkeypatch):
    # The dangerous case: the override equals the real checkpoint hash but the shipped config pins another one.
    # Without the check the manifest would be READY while its config_sha256 pins a different checkpoint.
    ckpt, ckpt_hash = checkpoint(tmp_path)
    config = tmp_path / 'cfg.json'
    config.write_text(json.dumps({'detector_checkpoint_sha256': 'd' * 64, 'framework': {'ultralytics': '8.3.0'},
                                  'data': {'split_manifest_sha256': H}}), encoding='utf-8')
    out = tmp_path / 'o'
    monkeypatch.setattr(sys, 'argv', ['b', 'manifest', '--checkpoint', str(ckpt), '--bundle', str(tmp_path),
                                      '--data-manifest', str(config), '--out-dir', str(out), '--config', str(config),
                                      '--expected-sha256', ckpt_hash])
    with pytest.raises(SystemExit, match='differs from detector_checkpoint_sha256'):
        load_driver().main()
    assert not (out / 'detector-model-manifest.json').exists()


def test_expected_sha_override_may_only_restate_the_config_hash():
    driver = load_driver()
    config = {'detector_checkpoint_sha256': 'a' * 64}
    assert driver.resolve_expected_sha256(None, config) == 'a' * 64
    assert driver.resolve_expected_sha256('A' * 64, config) == 'a' * 64
    with pytest.raises(SystemExit, match='differs'):
        driver.resolve_expected_sha256('b' * 64, config)


def test_evaluate_and_export_reject_override_that_differs_from_config(tmp_path):
    from types import SimpleNamespace
    ckpt, ckpt_hash = checkpoint(tmp_path)
    args = SimpleNamespace(checkpoint=str(ckpt), expected_sha256=ckpt_hash, device=None)
    with pytest.raises(SystemExit, match='differs'):
        load_driver().make_detector(args, {'detector_checkpoint_sha256': 'e' * 64})


# ---------- G2.1 script: never PASS on fewer than 20 checked images ----------
def load_g21():
    spec = importlib.util.spec_from_file_location('g21_script', REPO / 'scripts' / 'g21_reload_check.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_g21_gate_needs_at_least_20_checked_images_and_blocked_network():
    gate = load_g21().gate_passes
    assert gate(20, True, True)
    assert gate(500, True, True)
    assert not gate(0, True, True)          # --n 0 used to report PASS
    assert not gate(19, True, True)
    assert not gate(20, False, True)        # one image differs from the reference run
    assert not gate(20, True, False)        # network was reachable


@pytest.mark.parametrize('extra', [['--n', '0'], ['--n', '19'], ['--min-images', '5']])
def test_g21_cli_refuses_a_sample_below_the_minimum(tmp_path, monkeypatch, extra):
    # parser.error() exits before the detector is loaded and before the socket patch, so this test is side-effect free
    monkeypatch.setattr(sys, 'argv', ['g21', '--bundle', str(tmp_path), '--checkpoint', str(tmp_path / 'x.pt'),
                                      '--reference', str(tmp_path / 'r.jsonl'), *extra])
    with pytest.raises(SystemExit) as exc:
        load_g21().main()
    assert exc.value.code == 2


def test_detector_requirements_pin_ultralytics_and_keep_pillow_below_13():
    text = (REPO / 'requirements-detector.txt').read_text(encoding='utf-8')
    data = (REPO / 'requirements-data.txt').read_text(encoding='utf-8')
    assert 'ultralytics==8.3.0' in text and '-r requirements-data.txt' in text
    assert 'Pillow>=10.4,<13' in data     # the Kaggle image ships Pillow 13; the clean env must not


# ---------- committed artifacts ----------
def test_committed_config_pins_the_released_split_manifest():
    config = json.loads((REPO / 'configs' / 'detector-v1.json').read_text(encoding='utf-8'))
    assert config['data']['split_manifest_sha256'] == file_sha256(REPO / 'manifests/data-v1/split-manifest.json')
    assert config['detector_checkpoint_sha256'] == 'e8f5d425cf2daafbe6c8baac7fbd0e94ada8cba030e224c9ad26b0b5b4eb9a2a'


def test_committed_handoff_manifest_is_contract_valid():
    path = REPO / 'reports' / 'w2-detector' / 'detector-model-manifest.json'
    if not path.is_file():
        pytest.skip('handoff manifest not generated yet')
    validate_record('ModelManifest', json.loads(path.read_text(encoding='utf-8')))
