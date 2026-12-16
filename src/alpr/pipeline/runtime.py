"""Load the pinned B and C models for inference on pixels."""
from pathlib import Path

from alpr.detection.detector import YoloDetector
from alpr.pipeline.predict import PlatePipeline
from alpr.recognition.inference import PlateRecognizer

DETECTOR_SHA256 = "e8f5d425cf2daafbe6c8baac7fbd0e94ada8cba030e224c9ad26b0b5b4eb9a2a"
OCR_SHA256 = "ff1d38e0040d23aec53a2f952d8ea12b7ecdb7ccfe9787296ea927ddac4c84be"


def load_pipeline(detector_path: Path, ocr_path: Path, device="cpu", run_id="w3-bc"):
    detector = YoloDetector(detector_path, DETECTOR_SHA256, device=device)
    recognizer = PlateRecognizer(ocr_path, OCR_SHA256, device=device)
    return PlatePipeline(detector, recognizer, run_id)
