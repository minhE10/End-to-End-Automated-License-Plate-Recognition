"""Create an offline single-image or batch gallery, CSV and JSON."""
import argparse
from pathlib import Path
import sys


def main():
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="*", type=Path)
    parser.add_argument("--input-dir", type=Path, help="Read every file in this directory, including decode failures")
    parser.add_argument("--detector", type=Path, default=repo / "artifacts/detector/best.pt")
    parser.add_argument("--ocr", type=Path, default=repo / "artifacts/ocr/best.pt")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    paths = args.images + (sorted(p for p in args.input_dir.iterdir() if p.is_file()) if args.input_dir else [])
    if not paths or args.output.exists():
        parser.error("Supply images and choose a new output directory")
    sys.path.insert(0, str(repo / "src"))
    from alpr.offline import enable_offline
    enable_offline()
    from alpr.pipeline.runtime import load_pipeline
    from alpr.demo import run_batch
    try:
        pipeline = load_pipeline(args.detector, args.ocr, args.device, args.output.name)
        rows = run_batch(paths, pipeline, args.output)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Model/demo error: {type(exc).__name__}: {exc}\n")
    print(f"Saved {len(rows)}/{len(paths)} results to {args.output.resolve() / 'index.html'}")


if __name__ == "__main__":
    main()
