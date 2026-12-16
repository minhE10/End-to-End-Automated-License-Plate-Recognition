"""D latency: 20 warmups, 200 fixed dev IDs, batch 1, local models and no network."""
import argparse
import csv
import json
from pathlib import Path
import platform
import sys
from time import perf_counter


def main():
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=repo / "data/raw/alpr-dev-v1")
    parser.add_argument("--detector", type=Path, default=repo / "artifacts/detector/best.pt")
    parser.add_argument("--ocr", type=Path, default=repo / "artifacts/ocr/best.pt")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    sys.path.insert(0, str(repo / "src"))
    from alpr.offline import enable_offline
    enable_offline()
    import numpy as np
    import psutil
    import torch
    from PIL import Image
    from alpr.data.loading import read_samples, load_pixels, resolve_file
    from alpr.interfaces import RuntimeImage
    from alpr.pipeline.runtime import load_pipeline
    from alpr.evaluation.bundle import sha256, SPLIT_SHA256
    if sha256((args.bundle / "split-manifest.json").read_bytes()) != SPLIT_SHA256:
        raise ValueError("Dev split manifest mismatch")
    samples = read_samples(args.bundle, "dev")
    expected = json.loads((args.bundle / "split-manifest.json").read_text(encoding="utf8"))["members"]["dev"]
    if len(samples) != 500 or {s["sample_id"] for s in samples} != set(expected):
        raise ValueError("Expected all 500 frozen dev IDs")
    # Preserve annotation-file order as used in C's reload20, fixed before measurement.
    selected = samples[:200]
    torch.set_num_threads(4)
    process = psutil.Process()
    sync = lambda: torch.cuda.synchronize() if args.device == "cuda" else None
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync()
    started = perf_counter()
    pipeline = load_pipeline(args.detector, args.ocr, args.device, "d-latency")
    sync()
    model_load_ms = (perf_counter() - started) * 1000
    for sample in selected[:20]:
        result = pipeline.predict(RuntimeImage(sample["sample_id"], load_pixels(args.bundle, sample)))
        if result["status"] != "ok":
            raise ValueError(f"Warmup failed: {result['status']}")
    sync()
    rows = []
    for sample in selected:
        path = resolve_file(args.bundle, sample["runtime_image_path"])
        # Verify integrity separately from measured image decode time.
        load_pixels(args.bundle, sample)
        started = perf_counter()
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("RGB"))
        io_ms = (perf_counter() - started) * 1000
        sync()
        started = perf_counter()
        result = pipeline.predict(RuntimeImage(sample["sample_id"], pixels))
        sync()
        elapsed = (perf_counter() - started) * 1000
        if result["status"] != "ok":
            raise ValueError(f"Measured forward failed: {result['status']}")
        rows.append(dict(sample_id=sample["sample_id"], io_decode_ms=io_ms, pipeline_ms=elapsed,
                         io_plus_pipeline_ms=io_ms + elapsed, rss_bytes=process.memory_info().rss))
    quantiles = {name: dict(p50=float(np.percentile([r[name] for r in rows], 50)),
                           p95=float(np.percentile([r[name] for r in rows], 95)))
                 for name in ("io_decode_ms", "pipeline_ms", "io_plus_pipeline_ms")}
    summary = dict(warmups=20, measured_forwards=200, batch_size=1, model_load_ms=model_load_ms,
        quantiles_ms=quantiles, selection="First 200 dev IDs in frozen annotations file order",
        sample_ids=[s["sample_id"] for s in selected], split_manifest_sha256=SPLIT_SHA256,
        detector_sha256=pipeline.detector.checkpoint_sha256, ocr_sha256=pipeline.recognizer.digest,
        device=args.device, python=platform.python_version(), platform=platform.platform(),
        processor=platform.processor(), cpu_physical=psutil.cpu_count(logical=False),
        cpu_logical=psutil.cpu_count(), torch=torch.__version__, torch_threads=torch.get_num_threads(),
        ram_total_bytes=psutil.virtual_memory().total, peak_observed_rss_bytes=max(r["rss_bytes"] for r in rows),
        gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
        peak_allocated_vram_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
        synchronized=args.device == "cuda", python_network_guard=True,
        io_definition="PIL file open, RGB decode and ndarray; warm filesystem cache; excludes hash verification",
        pipeline_definition="Detector + crop + OCR; excludes file I/O and model loading")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "latency.csv").open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "latency.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"quantiles_ms": quantiles, "peak_observed_rss_bytes": summary["peak_observed_rss_bytes"]}, indent=2))


if __name__ == "__main__":
    main()
