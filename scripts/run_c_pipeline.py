"""Reproduce the W3 dev run or compare 20 original dev images offline."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def offline_guard(event, args):
    if event in {"socket.connect", "socket.sendto", "socket.sendmsg", "socket.getaddrinfo", "socket.gethostbyname"}:
        raise PermissionError("Network disabled during Python inference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["dev", "reload20"])
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--detector", required=True, type=Path)
    parser.add_argument("--ocr", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    if args.mode == "reload20":
        sys.addaudithook(offline_guard)
        import socket
        try:
            socket.getaddrinfo("example.invalid", 443)
        except PermissionError:
            pass
        else:
            raise RuntimeError("Network guard inactive")

    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "src"))
    from alpr.data.loading import read_samples, load_pixels
    from alpr.interfaces import RuntimeImage
    from alpr.pipeline.evaluate_dev import evaluate
    from alpr.pipeline.runtime import load_pipeline

    split = args.bundle / "split-manifest.json"
    if hashlib.sha256(split.read_bytes()).hexdigest() != "64144acff07c9a4bd55fb54d4bb6542258314416b4e9789897a09c5ba5d1d91b":
        raise ValueError("Expected Version 1 split manifest")
    pipeline = load_pipeline(args.detector, args.ocr, args.device)
    if args.mode == "dev":
        rows, metrics = evaluate(args.bundle, pipeline)
    else:
        reference = json.loads((repo / "reports/w3-pipeline/predictions.json").read_text(encoding="utf8"))
        expected = {r["sample_id"]: r for r in reference}
        rows = []
        for sample in read_samples(args.bundle, "dev")[:20]:
            key = sample["sample_id"]
            row = pipeline.predict(RuntimeImage(key, load_pixels(args.bundle, sample)))
            target = expected[key]
            if row["status"] != "ok" or row["text_nfc"] != target["text_nfc"]:
                raise ValueError(f"Status or text differs for {key}")
            delta = max(abs(a-b) for a, b in zip(row["selected_detection"]["bbox_xyxy"],
                                                 target["selected_detection"]["bbox_xyxy"]))
            if delta > 0.1:
                raise ValueError(f"Detection differs by {delta} pixels for {key}")
            rows.append(row)
        if len({r["sample_id"] for r in rows}) != 20:
            raise ValueError("Expected 20 unique dev images")
        metrics = dict(images=len(rows), matched=len(rows), device=args.device, python_network_guard=True,
                       comparison="status, exact text, bbox coordinates within 0.1 pixel of dev reference")
    args.output.mkdir(parents=True, exist_ok=False)
    for name, value in [("predictions", rows), ("metrics", metrics)]:
        (args.output / (name + ".json")).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
