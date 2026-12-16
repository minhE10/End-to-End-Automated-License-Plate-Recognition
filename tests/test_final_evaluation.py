import zipfile

import numpy as np
import pytest

from alpr.evaluation.bundle import extract_test_bundle
from alpr.evaluation.pipeline import evaluate_samples
from alpr.interfaces import RuntimeImage


def sample(sid):
    return dict(sample_id=sid, annotation=dict(bbox_xyxy=[0, 0, 4, 4], plate_text_nfc="AB"))


@pytest.mark.parametrize("ocr_failure", ["ocr_empty", "ocr_error"])
def test_all_images_and_ocr_errors_stay_in_denominators(ocr_failure):
    class Detector:
        def detect(self, image):
            assert isinstance(image, RuntimeImage)
            assert set(vars(image)) == {"sample_id", "pixels"}
            if image.sample_id == "missing":
                return []
            bbox = [4, 4, 6, 6] if image.sample_id == "wrongbox" else [0, 0, 4, 4]
            return [dict(sample_id=image.sample_id, detection_id="box", score=.9, bbox_xyxy=bbox)]

    class Recognizer:
        def recognize(self, crops):
            crop, = crops
            if crop.sample_id == "badocr" and not crop.crop_id.endswith(":gt"):
                if ocr_failure == "ocr_error":
                    raise RuntimeError("OCR failed")
                return [dict(status="ocr_empty", text_nfc="")]
            return [dict(status="ok", text_nfc="AB")]

    def load_image(row):
        if row["sample_id"] == "broken":
            raise OSError("Decode failed")
        return np.zeros((6, 6, 3), dtype=np.uint8)

    samples = [sample(sid) for sid in ["good", "missing", "badocr", "wrongbox", "broken"]]
    rows, metrics = evaluate_samples(samples, load_image, Detector(), Recognizer(), "fixture")
    assert len(rows) == metrics["pipeline_all"]["N"] == 5
    assert metrics["pipeline_all"]["exact"] == 2
    assert metrics["pipeline_all"]["edits"] == 6
    assert metrics["pipeline_all"]["gt_characters"] == 10
    assert metrics["joint_at_050"]["exact"] == 1
    assert metrics["ocr_gt_crops"]["exact"] == 4
    assert metrics["ocr_pred_matched"]["N"] == 2
    assert metrics["ocr_pred_matched"]["exact"] == 1
    assert metrics["coverage"]["Nunmatched"] == 3
    assert (metrics["detection"]["TP"], metrics["detection"]["FP"], metrics["detection"]["FN"]) == (2, 1, 3)
    assert metrics["status_counts"][ocr_failure] == 1


def test_no_matched_crops_reports_null_instead_of_perfect_ocr():
    class Detector:
        def detect(self, image):
            return []

    class Recognizer:
        def recognize(self, crops):
            return [dict(status="ok", text_nfc="AB")]

    _, metrics = evaluate_samples([sample("missing")], lambda row: np.zeros((6, 6, 3), dtype=np.uint8),
                                  Detector(), Recognizer(), "fixture")
    assert metrics["pipeline_all"]["exact"] == 0
    assert metrics["ocr_pred_matched"]["N"] == 0
    assert metrics["ocr_pred_matched"]["exact_accuracy"] is None


def test_rejects_duplicate_ids_before_inference():
    with pytest.raises(ValueError, match="unique IDs"):
        evaluate_samples([sample("same"), sample("same")], None, None, None, "fixture")


def test_zip_traversal_rejected_before_creating_output(tmp_path):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("../escape.txt", "unsafe")
    output = tmp_path / "bundle"
    with pytest.raises(ValueError, match="Unsafe ZIP path"):
        extract_test_bundle(archive, output, tmp_path)
    assert not output.exists()
    assert not (tmp_path / "escape.txt").exists()
