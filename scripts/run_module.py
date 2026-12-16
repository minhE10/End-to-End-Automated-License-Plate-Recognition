"""Run detection, OCR on a plate crop, or the full pipeline on one image."""

import argparse
import json
import os
import sys
from pathlib import Path
from uuid import uuid4


def main():
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["detect", "ocr", "pipeline"])
    parser.add_argument("image", type=Path, help="Full image for detect/pipeline; plate crop for ocr")
    parser.add_argument("--detector", type=Path, default=repo / "artifacts/detector/best.pt")
    parser.add_argument("--ocr", type=Path, default=repo / "artifacts/ocr/best.pt")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, help="New output directory; generated automatically when omitted")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    output = args.output if args.output is not None else repo / "reports/runs/modules" / f"{args.mode}-{uuid4().hex[:8]}"
    if output.exists():
        parser.error(f"Output already exists; choose a new directory: {output}")

    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    sys.path.insert(0, str(repo / "src"))
    import numpy as np
    from PIL import Image, ImageDraw

    from alpr.data.preprocessing import crop_rgb
    from alpr.detection.detector import YoloDetector, select_top1
    from alpr.interfaces import RuntimeCrop, RuntimeImage
    from alpr.pipeline.runtime import DETECTOR_SHA256, OCR_SHA256, load_pipeline
    from alpr.recognition.inference import PlateRecognizer

    try:
        with Image.open(args.image) as source:
            pixels = np.asarray(source.convert("RGB"))
        image = RuntimeImage("demo-001", pixels)
        selected = None
        if args.mode == "detect":
            detector = YoloDetector(args.detector, DETECTOR_SHA256, device=args.device)
            detections = detector.detect(image)
            selected = select_top1(detections)
            status = "ok" if selected is not None else "low_confidence" if detections else "no_detection"
            result = dict(sample_id=image.sample_id, status=status,
                          detections=detections, selected_detection=selected)
        elif args.mode == "ocr":
            recognizer = PlateRecognizer(args.ocr, OCR_SHA256, device=args.device)
            result, = recognizer.recognize([RuntimeCrop("demo-crop", image.sample_id, pixels)])
        else:
            pipeline = load_pipeline(args.detector, args.ocr, device=args.device, run_id=output.name)
            result = pipeline.predict(image)
            selected = result["selected_detection"]

        output.mkdir(parents=True, exist_ok=False)
        (output / "prediction.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if args.mode != "ocr":
            annotated = Image.fromarray(pixels)
            if selected is not None and result["status"] != "crop_error":
                bbox = selected["bbox_xyxy"]
                Image.fromarray(crop_rgb(pixels, bbox)).save(output / "crop.png")
                draw = ImageDraw.Draw(annotated)
                draw.rectangle(bbox, outline="lime", width=3)
                draw.text((bbox[0], max(0, bbox[1] - 15)), f"plate {selected['score']:.3f}", fill="lime")
            annotated.save(output / "annotated.png")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{type(exc).__name__}: {exc}\n")

    print(f"Input: {args.image.resolve()}")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Output: {output.resolve()}")
    return 1 if result["status"] in {"invalid_input", "crop_error", "ocr_error", "runtime_error"} else 0


if __name__ == "__main__":
    raise SystemExit(main())
