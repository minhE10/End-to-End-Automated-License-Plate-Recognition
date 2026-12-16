"""Evaluate the frozen B/C models on all 500 original Version 1 test images."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from uuid import uuid4


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "src"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=repo / "data/raw/alpr-test-v1")
    parser.add_argument("--detector", type=Path, default=repo / "artifacts/detector/best.pt")
    parser.add_argument("--ocr", type=Path, default=repo / "artifacts/ocr/best.pt")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--freeze", type=Path, help="Optional earlier model/config freeze record to verify")
    args = parser.parse_args()
    output = args.output if args.output is not None else repo / "reports/runs" / ("test-eval-" + uuid4().hex[:8])
    if output.exists():
        parser.error("Choose a new output directory")

    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import torch
    from jsonschema import Draft202012Validator
    from alpr.data.loading import load_pixels, read_samples
    from alpr.evaluation.bundle import sha256, verify_test_bundle
    from alpr.evaluation.pipeline import evaluate_samples
    from alpr.pipeline.runtime import load_pipeline

    if args.freeze is not None:
        earlier = json.loads(args.freeze.read_text(encoding="utf-8"))
        for name, digest in earlier["files"].items():
            if sha256((repo / name).read_bytes()) != digest:
                raise ValueError(f"Previously frozen file changed: {name}")
    verification = verify_test_bundle(args.bundle, repo)
    pipeline = load_pipeline(args.detector, args.ocr, device=args.device, run_id=output.name)
    schema = json.loads((repo / "docs/plan/data-contract.json").read_text(encoding="utf-8"))
    validate_sample = Draft202012Validator({"$ref": "#/$defs/Sample", "$defs": schema["$defs"]})
    validate_result = Draft202012Validator({"$ref": "#/$defs/PipelineResult", "$defs": schema["$defs"]})
    code = sorted(path for directory in (repo / "src", repo / "scripts") for path in directory.rglob("*.py"))
    code_hashes = {path.relative_to(repo).as_posix(): sha256(path.read_bytes()) for path in code}
    manifest = dict(status="RUNNING", started_at_utc=datetime.now(timezone.utc).isoformat(),
                    dataset="minh3m25/alpr-test", dataset_version=1, split="test", expected_images=500,
                    bundle=str(args.bundle.resolve()), verification=verification,
                    detector_sha256=pipeline.detector.checkpoint_sha256, ocr_sha256=pipeline.recognizer.digest,
                    inference_config=json.loads((repo / "reports/w3-pipeline/inference-config.json").read_text(encoding="utf-8")),
                    git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
                    git_branch=subprocess.check_output(["git", "branch", "--show-current"], cwd=repo, text=True).strip(),
                    code_sha256=code_hashes, device=args.device, python=platform.python_version(),
                    torch=torch.__version__, torch_threads=torch.get_num_threads(),
                    packages={item.metadata["Name"]: item.version for item in distributions()},
                    definitions=dict(e2e="Exact NFC text on every image; failure text is empty",
                                     cer="Sum Levenshtein edits / sum GT Unicode codepoints after NFC",
                                     ocr_pred_matched="Top-1 crop valid and IoU >= 0.50; OCR errors kept",
                                     joint_at_050="Top-1 IoU >= 0.50 AND exact text / all test images"))
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run-manifest.json", manifest)
    write_json(output / "test-exposure.json", dict(authorized_by="User explicitly requested downloading and evaluating the test dataset",
               first_label_read_at_utc=datetime.now(timezone.utc).isoformat(),
               purpose="Evaluate frozen checkpoints; no model/threshold/decoder tuning",
               model_and_code_freeze="run-manifest.json"))
    samples = read_samples(args.bundle, "test")
    split = json.loads((args.bundle / "split-manifest.json").read_text(encoding="utf-8"))
    if len(samples) != 500 or {sample["sample_id"] for sample in samples} != set(split["members"]["test"]):
        raise ValueError("Incomplete or unexpected test coverage")
    for sample in samples:
        validate_sample.validate(sample)
    print("Verified Version 1 test data and frozen B/C checkpoints. Evaluating 500 images...", flush=True)
    started = perf_counter()
    with (output / "predictions.jsonl").open("x", encoding="utf-8") as predictions:
        def save_row(row, done, total):
            validate_result.validate(row["pipeline"])
            predictions.write(json.dumps(row, ensure_ascii=False) + "\n")
            if done % 25 == 0 or done == total:
                predictions.flush()
                print(f"Evaluated {done}/{total}; elapsed {perf_counter() - started:.1f}s", flush=True)
        rows, metrics = evaluate_samples(samples, lambda sample: load_pixels(args.bundle, sample),
                                        pipeline.detector, pipeline.recognizer, output.name, on_row=save_row)
    if len(rows) != 500 or len({row["sample_id"] for row in rows}) != 500:
        raise ValueError("Result coverage differs from frozen test inventory")
    for name, digest in code_hashes.items():
        if sha256((repo / name).read_bytes()) != digest:
            raise ValueError(f"Evaluation code changed during run: {name}")
    if sha256(args.detector.read_bytes()) != manifest["detector_sha256"] or sha256(args.ocr.read_bytes()) != manifest["ocr_sha256"]:
        raise ValueError("Checkpoint changed during evaluation")
    write_json(output / "metrics.json", metrics)
    write_json(output / "errors.json", [row for row in rows if not row["exact"]])
    manifest.update(status="COMPLETED", completed_at_utc=datetime.now(timezone.utc).isoformat(),
                    evaluated_images=len(rows), evaluation_seconds=perf_counter() - started,
                    metrics_sha256=sha256((output / "metrics.json").read_bytes()),
                    predictions_sha256=sha256((output / "predictions.jsonl").read_bytes()))
    write_json(output / "run-manifest.json", manifest)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("Output:", output.resolve())


if __name__ == "__main__":
    main()
