import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("predicted,truth,kinds", [
    ("皖A123", "皖AA123", ["deletion"]),
    ("浙A123", "皖A123", ["substitution"]),
    ("皖A0123", "皖A123", ["insertion"]),
    ("e\u0301", "é", []),
])
def test_unicode_edit_taxonomy(predicted, truth, kinds):
    assert [op["kind"] for op in script("analyze_d").alignment(predicted, truth)] == kinds


def test_release_rejects_tampering_and_unlisted_runtime_gold(tmp_path):
    verify = script("verify_d_release").verify
    runtime = tmp_path / "runtime" / "model.bin"
    runtime.parent.mkdir()
    runtime.write_bytes(b"frozen")
    run = tmp_path / "evaluation/test/run-manifest.json"
    run.parent.mkdir(parents=True)
    run.write_text("{}", encoding="utf8")
    def record(path):
        data = path.read_bytes()
        return dict(path=path.relative_to(tmp_path).as_posix(), size_bytes=len(data),
                    sha256=hashlib.sha256(data).hexdigest())
    manifest = dict(status="READY", release_id="fixture", runtime_inventory=[record(runtime)],
                    evaluation_inventory=[record(run)], frozen_run_manifest_sha256=record(run)["sha256"])
    (tmp_path / "release-manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    assert verify(tmp_path)["status"] == "VERIFIED"
    (runtime.parent / "test-gold.json").write_text("secret", encoding="utf8")
    with pytest.raises(ValueError, match="Unlisted"):
        verify(tmp_path)
    (runtime.parent / "test-gold.json").unlink()
    runtime.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify(tmp_path)


def test_offline_guard_blocks_network_in_isolated_process():
    result = subprocess.run([sys.executable, "-c", "from alpr.offline import enable_offline; enable_offline(); "
                             "import socket; socket.getaddrinfo('example.invalid',443)"],
                            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
                            capture_output=True, text=True)
    assert result.returncode != 0 and "Network disabled" in result.stderr


def test_plan_validator_ignores_environment_and_generated_runs(tmp_path):
    validator = script("validate_plan")
    validator.ROOT = tmp_path
    for name in ("docs/plan/config.json", ".venv/Lib/foreign.json", "reports/runs/generated.json",
                 "data/raw/labels.json", "dist/runtime.json"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf8")
    assert [p.relative_to(tmp_path).as_posix() for p in validator.project_files("*.json")] == ["docs/plan/config.json"]
