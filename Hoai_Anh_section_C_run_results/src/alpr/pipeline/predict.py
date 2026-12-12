"""Pixel-only detector to OCR adapter."""
from time import perf_counter

from alpr.data.preprocessing import crop_rgb, validate_rgb
from alpr.interfaces import RuntimeCrop


class PlatePipeline:
    def __init__(self, detector, recognizer, run_id, threshold=0.25):
        self.detector = detector
        self.recognizer = recognizer
        self.run_id = run_id
        self.threshold = threshold

    def predict(self, image):
        started = perf_counter()
        result = dict(contract_version='alpr-contract-v1', sample_id=image.sample_id, status='invalid_input',
                      selected_detection=None, ocr=None, text_nfc='', error_code=None, run_id=self.run_id)
        try:
            validate_rgb(image.pixels)
            result['status'] = 'runtime_error'
            detections = self.detector.detect(image)
            if not detections:
                result['status'] = 'no_detection'
            else:
                top = min(detections, key=lambda row: (-row['score'], row['bbox_xyxy']))
                if top['score'] < self.threshold:
                    result['status'] = 'low_confidence'
                else:
                    result.update(status='crop_error', selected_detection=top)
                    pixels = crop_rgb(image.pixels, top['bbox_xyxy'])
                    result['status'] = 'ocr_error'
                    crop = RuntimeCrop(top['detection_id'], image.sample_id, pixels)
                    ocr, = self.recognizer.recognize([crop])
                    result.update(ocr=ocr, status=ocr['status'], text_nfc=ocr['text_nfc'])
        except Exception as exc:
            result['error_code'] = type(exc).__name__
        result['latency_ms'] = (perf_counter() - started) * 1000
        return result

