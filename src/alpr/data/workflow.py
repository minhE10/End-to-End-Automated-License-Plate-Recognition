"""Stage orchestration for the self-contained A notebook."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import uuid
import xml.etree.ElementTree as ET

from .audit import inspect_source
from .delivery import verify_bundle
from .prepare import file_sha256, prepare_data
from .source_pool import atomic_json


def run_selfchecks(code_root: Path, work: Path, snapshot: str) -> dict:
    path = work / 'selfcheck-report.json'
    if path.exists():
        cached = json.loads(path.read_text(encoding='utf-8'))
        if cached.get('snapshot') == snapshot and cached.get('status') == 'PASS':
            print('Reusing successful self-checks for this exact code snapshot.', flush=True)
            return cached
    work.mkdir(parents=True, exist_ok=True)
    junit = work / 'selfcheck-junit.xml'
    temporary = work / ('t-' + uuid.uuid4().hex[:8])
    command = [sys.executable, '-m', 'pytest', str(code_root / 'tests/test_data_a.py'),
               str(code_root / 'tests/test_a_workflow.py'), '-q', '--tb=short',
               '--basetemp', str(temporary), '--junitxml', str(junit)]
    # tests/conftest.py adds code_root/src. No pip/network calls or GPU required.
    result = subprocess.run(command, cwd=code_root, capture_output=True, text=True)
    (work / 'selfcheck-log.txt').write_text(result.stdout + result.stderr, encoding='utf-8')
    print(result.stdout[-6000:], flush=True)
    if result.returncode != 0:
        raise RuntimeError('Data-tool self-check failed; read selfcheck-log.txt before processing real data')
    tree = ET.parse(junit)
    tests = sum(int(s.get('tests', 0)) for s in tree.getroot().iter('testsuite'))
    report = {'status': 'PASS', 'tests': tests, 'snapshot': snapshot,
              'junit_sha256': file_sha256(junit), 'scope': 'synthetic code fixtures only, not real-data QA'}
    atomic_json(path, report)
    return report


def cached_audit(source: Path, output: Path, source_url: str, legacy: Path | None = None) -> tuple[dict, Path]:
    for directory in (output, legacy):
        if directory is None:
            continue
        path = directory / 'source-audit.json'
        if not path.is_file():
            continue
        report = json.loads(path.read_text(encoding='utf-8'))
        same_root = report.get('source_root') == str(source.resolve())
        if not same_root and report.get('source_root') is None:
            # Legacy preview reports lacked source_root. This cache is only for viewing;
            # the pool stage still measures the full archive's byte identity.
            archive_matches = []
            for item in report.get('archives', []):
                candidate = (source / item['path']).resolve()
                archive_matches.append(candidate.is_relative_to(source.resolve()) and candidate.is_file()
                                       and candidate.stat().st_size == item['size_bytes'])
            same_root = bool(archive_matches) and all(archive_matches)
        if (same_root and report.get('source_reference') == source_url
                and report.get('valid_annotations', 0) > 0
                and report.get('preview_files') and all((directory / name).is_file() for name in report['preview_files'])):
            print('Using cached preview only; full source-pool stage will fingerprint the archive.', flush=True)
            return report, directory
    return inspect_source(source, output, sample_size=6, source_reference=source_url), output


def prepare_or_resume(source: Path, output: Path, contract: Path, quotas: dict,
                      pool_size: int, source_url: str, source_version: str,
                      source_metadata: dict, preview: bool = False) -> dict:
    report_path = output / 'preparation-report.json'
    marker_path = output / 'prepare-checkpoint.json'
    expected = {'prepare_version': 'prepare-resumable-v2', 'source': str(source.resolve()),
                'quotas': quotas, 'pool_size': pool_size, 'preview': preview,
                'source_reference': source_url, 'source_version': source_version,
                'source_metadata': source_metadata}
    if report_path.is_file() and marker_path.is_file():
        marker = json.loads(marker_path.read_text(encoding='utf-8'))
        if marker['settings'] != expected:
            raise ValueError('completed output uses a different frozen configuration; choose a new release directory')
        verify_bundle(output, contract)
        print('Reusing verified prepared bundle; frozen IDs/split and manual QA are preserved.', flush=True)
        return json.loads(report_path.read_text(encoding='utf-8'))
    return prepare_data(source, output, contract, quotas, pool_size=pool_size, preview=preview,
                        source_reference=source_url, source_version=source_version,
                        resume=True, source_metadata=source_metadata)
