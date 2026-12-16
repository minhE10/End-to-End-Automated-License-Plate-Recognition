"""Score detection, OCR and the pixel-only pipeline without dropping failed images."""

from collections import Counter
import math

from alpr.data.preprocessing import crop_rgb
from alpr.evaluation.detection import evaluate_detection
from alpr.evaluation.metrics import edit_distance, iou, text_metrics
from alpr.interfaces import RuntimeCrop, RuntimeImage
from alpr.pipeline.predict import PlatePipeline


class RecordingDetector:
    def __init__(self, detector):
        self.detector = detector
        self.detections = []

    def detect(self, image):
        self.detections = list(self.detector.detect(image))
        return self.detections


def wilson95(exact, count):
    if not count:
        return None
    z = 1.959963984540054
    p = exact / count
    scale = 1 + z * z / count
    center = (p + z * z / (2 * count)) / scale
    radius = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / scale
    return [max(0., center - radius), min(1., center + radius)]


def evaluate_samples(samples, load_image, detector, recognizer, run_id, on_row=None):
    ids = [sample["sample_id"] for sample in samples]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected nonempty samples with unique IDs")
    recording = RecordingDetector(detector)
    pipeline = PlatePipeline(recording, recognizer, run_id, threshold=0.25)
    rows, all_detections, pipeline_pairs, gt_pairs, matched_pairs = [], [], [], [], []
    gt_boxes = {sample["sample_id"]: sample["annotation"]["bbox_xyxy"] for sample in samples}
    selected_count = crop_valid_count = joint_count = 0
    statuses = Counter()
    for sample in samples:
        sid = sample["sample_id"]
        truth = sample["annotation"]["plate_text_nfc"]
        recording.detections = []
        pixels = None
        gt_ocr = dict(status="ocr_error", text_nfc="", error_code=None)
        try:
            pixels = load_image(sample)
        except Exception as exc:
            prediction = dict(contract_version="alpr-contract-v1", sample_id=sid, status="invalid_input",
                              selected_detection=None, ocr=None, text_nfc="", error_code=type(exc).__name__,
                              run_id=run_id, latency_ms=0.)
            gt_ocr["error_code"] = type(exc).__name__
        else:
            prediction = pipeline.predict(RuntimeImage(sid, pixels))
            try:
                gt_crop = crop_rgb(pixels, gt_boxes[sid])
                gt_ocr, = recognizer.recognize([RuntimeCrop(sid + ":gt", sid, gt_crop)])
            except Exception as exc:
                gt_ocr = dict(status="ocr_error", text_nfc="", error_code=type(exc).__name__)
        selected = prediction["selected_detection"]
        overlap = iou(selected["bbox_xyxy"], gt_boxes[sid]) if selected else 0.
        crop_valid = selected is not None and prediction["status"] in {"ok", "ocr_empty", "ocr_error"}
        matched = crop_valid and overlap >= 0.50
        predicted = prediction["text_nfc"] if prediction["status"] == "ok" else ""
        gt_predicted = gt_ocr["text_nfc"] if gt_ocr["status"] == "ok" else ""
        pair = (predicted, truth)
        pipeline_pairs.append(pair)
        gt_pairs.append((gt_predicted, truth))
        if matched:
            matched_pairs.append(pair)
        selected_count += int(selected is not None)
        crop_valid_count += int(crop_valid)
        joint_count += int(matched and prediction["status"] == "ok" and edit_distance(predicted, truth) == 0)
        statuses[prediction["status"]] += 1
        all_detections.extend(recording.detections)
        row = dict(sample_id=sid, pipeline=prediction, detections=recording.detections,
                   ocr_gt_crop=gt_ocr, ground_truth=sample["annotation"], top1_iou=overlap,
                   crop_valid=crop_valid, matched=matched, pipeline_scored_text=predicted,
                   exact=edit_distance(predicted, truth) == 0,
                   edit_distance=edit_distance(predicted, truth))
        rows.append(row)
        if on_row:
            on_row(row, len(rows), len(samples))
    count = len(samples)
    pipeline_metrics = text_metrics(pipeline_pairs)
    pipeline_metrics["exact_accuracy_wilson95"] = wilson95(pipeline_metrics["exact"], count)
    metrics = dict(detection=evaluate_detection(all_detections, gt_boxes, conf=0.25),
                   ocr_gt_crops=text_metrics(gt_pairs), ocr_pred_matched=text_metrics(matched_pairs),
                   pipeline_all=pipeline_metrics,
                   joint_at_050=dict(N=count, exact=joint_count, accuracy=joint_count / count,
                                     accuracy_wilson95=wilson95(joint_count, count)),
                   coverage=dict(N=count, Nselected=selected_count, Ncrop_valid=crop_valid_count,
                                 Nmatched=len(matched_pairs), Nunmatched=count - len(matched_pairs),
                                 matched_coverage=len(matched_pairs) / count),
                   status_counts=dict(statuses), failure_counts={key: value for key, value in statuses.items() if key != "ok"})
    return rows, metrics
