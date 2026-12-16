"""Contract validation and ModelManifest builder for the detector (owner: B).

Every record we publish (ModelManifest, OCRCrop, DetectionPrediction) is validated against
docs/plan/data-contract.json before it is written. Tunable parameters that are not part of the
schema live in the frozen config file (hashed as config_sha256), not in the manifest.
"""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .detector import file_sha256

CONTRACT_PATH = Path(__file__).resolve().parents[3] / 'docs' / 'plan' / 'data-contract.json'
DETECTOR_PREPROCESS_VERSION = 'ultralytics-letterbox640-rgb-v1'
CROP_PREPROCESS_VERSION = 'gray32x160-bilinear-pad127-v1'  # preprocessing C applies to these crops


class ContractError(ValueError):
    """A record does not satisfy the data contract."""


def _validator(def_name: str, contract_path: Path = CONTRACT_PATH):
    import jsonschema  # data extra (requirements-data.txt)
    contract = json.loads(Path(contract_path).read_text(encoding='utf-8'))
    schema = {'$schema': 'https://json-schema.org/draft/2020-12/schema',
              '$ref': f'#/$defs/{def_name}', '$defs': contract['$defs']}
    return jsonschema.Draft202012Validator(schema)


def validate_record(def_name: str, record: Mapping[str, Any], contract_path: Path = CONTRACT_PATH) -> None:
    errors = sorted(_validator(def_name, contract_path).iter_errors(record), key=lambda e: list(e.path))
    if errors:
        raise ContractError(f'{def_name} invalid: ' + '; '.join(
            f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors[:5]))


def validate_records(def_name: str, records: Iterable[Mapping[str, Any]], contract_path: Path = CONTRACT_PATH) -> int:
    validator = _validator(def_name, contract_path)
    count = 0
    for index, record in enumerate(records):
        errors = list(validator.iter_errors(record))
        if errors:
            raise ContractError(f'{def_name} record #{index} invalid: {errors[0].message}')
        count += 1
    return count


def artifact_record(root: Path, relative: str, role: str) -> dict:
    path = root / relative
    return {'path': relative.replace('\\', '/'), 'sha256': file_sha256(path),
            'size_bytes': path.stat().st_size, 'role': role}


def build_model_manifest(*, checkpoint_sha256: str, framework_version: str, config_sha256: str,
                         data_manifest_sha256: str, split_manifest_sha256: str,
                         artifacts: list[dict], created_at: str | None = None) -> dict:
    """ModelManifest (status READY) for the detector; validated against the contract before return."""
    manifest = {
        'contract_version': 'alpr-contract-v1',
        'manifest_version': 'alpr-manifest-v1',
        'status': 'READY',
        'created_at': created_at or _dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds'),
        'model_kind': 'detector',
        'architecture': 'yolov8n',
        'framework_version': framework_version,
        'checkpoint_sha256': checkpoint_sha256,
        'data_manifest_sha256': data_manifest_sha256,
        'split_manifest_sha256': split_manifest_sha256,
        'config_sha256': config_sha256,
        'charset_sha256': None,       # detector has no charset
        'preprocess_version': DETECTOR_PREPROCESS_VERSION,
        'decoder_version': None,      # detector has no CTC decoder
        'artifacts': artifacts,
    }
    validate_record('ModelManifest', manifest)
    return manifest
