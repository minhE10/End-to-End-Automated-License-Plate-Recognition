"""Six D demo fixtures; model faults are injected, not claimed as natural examples."""
import json

import numpy as np
from PIL import Image
import pytest

from alpr.demo import run_batch
from alpr.detection.detector import CheckpointError, YoloDetector
from alpr.pipeline.predict import PlatePipeline


class Detector:
    def __init__(self, empty=False):
        self.empty = empty

    def detect(self, image):
        assert image.sample_id.startswith("image-")
        assert set(vars(image)) == {"pixels", "sample_id"}
        return [] if self.empty else [dict(sample_id=image.sample_id, detection_id="d0",
                                             bbox_xyxy=[0, 0, 4, 4], score=.9)]


class Recognizer:
    def __init__(self, empty=False):
        self.empty = empty

    def recognize(self, crops):
        return [dict(status="ocr_empty" if self.empty else "ok", text_nfc="" if self.empty else "ABC123",
                     confidence=None if self.empty else .8)]


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "not-a-label.jpg"
    Image.fromarray(np.zeros((6, 6, 3), dtype=np.uint8)).save(path)
    return path


def test_single_valid_image(image, tmp_path):
    output = tmp_path / "demo"
    rows = run_batch([image], PlatePipeline(Detector(), Recognizer(), "demo"), output)
    assert rows[0]["prediction"]["text_nfc"] == "ABC123"
    assert (output / "index.html").is_file() and (output / "predictions.csv").is_file()
    assert json.loads((output / "predictions.json").read_text(encoding="utf8")) == rows


def test_batch_keeps_every_input_in_order(image, tmp_path):
    rows = run_batch([image, tmp_path / "missing.jpg", image],
                     PlatePipeline(Detector(), Recognizer(), "demo"), tmp_path / "demo")
    assert [r["prediction"]["status"] for r in rows] == ["ok", "invalid_input", "ok"]
    assert [r["prediction"]["sample_id"] for r in rows] == ["image-0001", "image-0002", "image-0003"]


def test_no_detection(image, tmp_path):
    rows = run_batch([image], PlatePipeline(Detector(True), Recognizer(), "demo"), tmp_path / "demo")
    assert rows[0]["prediction"]["status"] == "no_detection"


def test_decode_error(tmp_path):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not an image")
    rows = run_batch([path], PlatePipeline(Detector(), Recognizer(), "demo"), tmp_path / "demo")
    assert rows[0]["prediction"]["status"] == "invalid_input"
    assert rows[0]["prediction"]["error_code"] == "UnidentifiedImageError"


def test_ocr_empty(image, tmp_path):
    rows = run_batch([image], PlatePipeline(Detector(), Recognizer(True), "demo"), tmp_path / "demo")
    assert rows[0]["prediction"]["status"] == "ocr_empty"


def test_manifest_mismatch_rejected_before_model_deserialization(tmp_path):
    checkpoint = tmp_path / "wrong.pt"
    checkpoint.write_bytes(b"wrong model")
    def forbidden_loader(path):
        pytest.fail("A wrong-hash checkpoint must not be deserialized")
    with pytest.raises(CheckpointError, match="sha256 mismatch"):
        YoloDetector(checkpoint, "0" * 64, model_loader=forbidden_loader)
