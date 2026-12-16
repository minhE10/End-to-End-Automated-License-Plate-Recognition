"""Build a local D submission with an isolated runtime and separate evaluation evidence."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


def main():
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--python", type=Path, default=Path(sys.executable), help="Fresh environment Python for packaged offline smoke")
    parser.add_argument("--smoke-output", type=Path, required=True, help="New demo output directory outside the release")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output.with_suffix(".zip").exists() or args.smoke_output.exists():
        parser.error("Choose a new release directory")
    sys.path.insert(0, str(repo / "src"))
    from alpr.pipeline.runtime import DETECTOR_SHA256, OCR_SHA256
    from jsonschema import Draft202012Validator
    from verify_d_release import verify
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    for path, digest in ((repo / "artifacts/detector/best.pt", DETECTOR_SHA256),
                         (repo / "artifacts/ocr/best.pt", OCR_SHA256)):
        if sha(path) != digest:
            raise ValueError("Frozen checkpoint changed")
    output.mkdir(parents=True, exist_ok=False)

    def copy(source, relative):
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / source, destination)

    runtime = ["src/alpr/__init__.py", "src/alpr/interfaces.py", "src/alpr/offline.py", "src/alpr/demo.py",
               "src/alpr/data/__init__.py", "src/alpr/data/charset.py", "src/alpr/data/preprocessing.py",
               "src/alpr/detection/detector.py", "src/alpr/pipeline/runtime.py", "src/alpr/pipeline/predict.py",
               "src/alpr/recognition/crnn.py", "src/alpr/recognition/inference.py", "scripts/demo.py",
               "artifacts/detector/best.pt", "artifacts/ocr/best.pt", "requirements-d-windows-cpu.txt"]
    for name in runtime:
        copy(name, "runtime/" + name)
    copy("demo/README.md", "runtime/README.md")
    copy("reports/w3-pipeline/inference-config.json", "runtime/configs/inference-config.json")
    copy("manifests/data-v1/charset.json", "runtime/configs/charset.json")
    dev = repo / "data/raw/alpr-dev-v1/annotations/dev-samples.jsonl"
    sample = json.loads(dev.read_text(encoding="utf8").splitlines()[0])
    copy("data/raw/alpr-dev-v1/" + sample["runtime_image_path"], "runtime/samples/valid.jpg")
    from PIL import Image
    Image.new("RGB", (720, 640), "#808080").save(output / "runtime/samples/blank.png")
    (output / "runtime/samples/broken.jpg").write_bytes(b"Intentional decode-error fixture")
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [str(args.python.resolve()), str(output / "runtime/scripts/demo.py"), "--input-dir", "samples",
               "--output", str(args.smoke_output.resolve())]
    completed = subprocess.run(command, cwd=output / "runtime", env=environment, capture_output=True, text=True)
    if completed.returncode:
        raise RuntimeError(f"Packaged offline demo failed: {completed.stdout}\n{completed.stderr}")
    results = json.loads((args.smoke_output / "predictions.json").read_text(encoding="utf8"))
    if [r["prediction"]["status"] for r in results] != ["no_detection", "invalid_input", "ok"]:
        raise ValueError("Packaged batch statuses differ from the three fixture expectations")
    reference = json.loads((repo / "reports/w3-pipeline/predictions.json").read_text(encoding="utf8"))
    target = next(row for row in reference if row["sample_id"] == sample["sample_id"])
    if results[2]["prediction"]["text_nfc"] != target["text_nfc"]:
        raise ValueError("Packaged dev prediction differs from frozen C reference")
    acceptance = output / "evaluation/acceptance"
    acceptance.mkdir(parents=True)
    (acceptance / "packaged-offline-smoke.json").write_text(json.dumps(dict(status="PASS", images=3,
        statuses=[r["prediction"]["status"] for r in results], exact_dev_reference=True,
        python=str(args.python.resolve()), network_guard=True, source_tree_imports=False), indent=2) + "\n", encoding="utf8")
    directories = {"reports/runs/test-eval-v1/evaluation": "evaluation/test",
                   "reports/runs/d-analysis": "evaluation/analysis",
                   "reports/runs/d-latency": "evaluation/latency",
                   "reports/runs/d-reload20": "evaluation/reload20",
                   "reports/w4-d": "evaluation/acceptance"}
    for source, destination in directories.items():
        for path in (repo / source).rglob("*"):
            if path.is_file():
                copy(path.relative_to(repo), destination + "/" + path.relative_to(repo / source).as_posix())
    for name in ("ocr-ablation.csv", "metrics.json", "run-manifest.json", "clean-cpu-reload20.json"):
        copy("reports/w3-pipeline/" + name, "evaluation/c-dev/" + name)
    # Keep all evaluator/reproduction sources separate from the small runtime allowlist.
    for directory in ("src", "scripts", "tests"):
        for path in (repo / directory).rglob("*.py"):
            copy(path.relative_to(repo), "evaluation/source/" + path.relative_to(repo).as_posix())
    for path in (repo / "manifests/data-v1").glob("*.json"):
        copy(path.relative_to(repo), "evaluation/source/" + path.relative_to(repo).as_posix())
    for name in ("pyproject.toml", "requirements-d-windows-cpu.txt", "docs/plan/data-contract.json",
                 "reports/w3-pipeline/inference-config.json", "reports/w3-pipeline/predictions.json"):
        copy(name, "evaluation/source/" + name)
    copy("reports/runs/test-eval-v1/pre-evaluation-freeze.json", "evaluation/test/pre-evaluation-freeze.json")
    copy("docs/plan/data-contract.json", "evaluation/data-contract.json")
    copy("scripts/verify_d_release.py", "verify_release.py")
    copy("handoff/W4_D.md", "evaluation/acceptance/W4_D.md")
    (output / "README.md").write_text("# ALPR — D technical submission\n\n"
        "From this directory run `python verify_release.py .` to verify the file inventory.\n\n"
        "Run the demo from `runtime/` using its README.md. Three fixtures are included in runtime/samples.\n"
        "The runtime contains no evaluation gold. Private test evidence and error crops are under evaluation/.\n\n"
        "Test: 454/500 exact (90.8%); 82/3500 character edits (CER 2.3429%).\n"
        "The written project report, slides and demo script are excluded at the user's request.\n"
        "G4 is an automated technical check; lead sign-off is separate.\n", encoding="utf8")
    candidate = json.loads((repo / "reports/w3-pipeline/release-candidate.json").read_text(encoding="utf8"))
    manifest = {key: value for key, value in candidate.items() if key not in {"runtime_inventory", "evaluation_inventory"}}
    manifest.update(status="READY", created_at=datetime.now(timezone.utc).isoformat(), release_id=output.name,
                    git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
                    frozen_run_manifest_sha256=sha(output / "evaluation/test/run-manifest.json"))
    for scope in ("runtime", "evaluation"):
        manifest[scope + "_inventory"] = [dict(path=p.relative_to(output).as_posix(), sha256=sha(p),
            size_bytes=p.stat().st_size, role="checkpoint" if p.suffix == ".pt" else "runtime" if scope == "runtime" else "evidence")
            for p in sorted((output / scope).rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]
    evidence = json.loads((repo / "reports/w4-d/g4-evidence.json").read_text(encoding="utf8"))
    manifest["gate_decisions"]["G4"] = evidence["technical_result"]
    schema = json.loads((repo / "docs/plan/data-contract.json").read_text(encoding="utf8"))
    Draft202012Validator({"$ref": "#/$defs/ReleaseManifest", "$defs": schema["$defs"]}).validate(manifest)
    (output / "release-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps(verify(output), indent=2))
    # An outer inventory includes the manifest and entry points, keeping the hash graph acyclic.
    checksums = {p.relative_to(output).as_posix(): sha(p) for p in sorted(output.rglob("*")) if p.is_file()}
    (output / "SHA256SUMS.json").write_text(json.dumps(checksums, indent=2) + "\n", encoding="utf8")
    archive = output.with_suffix(".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as zipped:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                zipped.write(path, output.name + "/" + path.relative_to(output).as_posix())
    archive.with_suffix(".zip.sha256").write_text(sha(archive) + "  " + archive.name + "\n", encoding="ascii")
    print(f"Submission ZIP: {archive} ({archive.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
