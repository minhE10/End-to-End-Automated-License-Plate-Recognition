from alpr.detection.detector import select_top1, sort_detections
from alpr.evaluation.detection import evaluate_detection


def pred(sid, box, score):
    return {'sample_id': sid, 'bbox_xyxy': box, 'score': score}


def test_perfect_detector():
    gt = {'a': [0, 0, 10, 10], 'b': [5, 5, 20, 20]}
    m = evaluate_detection([pred('a', [0, 0, 10, 10], .9), pred('b', [5, 5, 20, 20], .8)], gt)
    assert m['precision'] == 1 and m['recall'] == 1
    assert m['mAP50'] > 0.99 and m['mAP50_95'] > 0.99


def test_missing_prediction_counts_as_fn():
    gt = {'a': [0, 0, 10, 10], 'b': [5, 5, 20, 20]}
    m = evaluate_detection([pred('a', [0, 0, 10, 10], .9)], gt)
    assert (m['TP'], m['FP'], m['FN']) == (1, 0, 1) and m['recall'] == 0.5


def test_wrong_box_is_fp_and_fn():
    m = evaluate_detection([pred('a', [50, 50, 60, 60], .9)], {'a': [0, 0, 10, 10]})
    assert (m['TP'], m['FP'], m['FN']) == (0, 1, 1) and m['mAP50'] == 0


def test_no_predictions():
    m = evaluate_detection([], {'a': [0, 0, 10, 10]})
    assert m['precision'] == 0 and m['no_predictions'] and m['recall'] == 0


def test_low_conf_excluded_from_pr_only():
    gt = {'a': [0, 0, 10, 10]}
    m = evaluate_detection([pred('a', [0, 0, 10, 10], .1)], gt, conf=0.25)
    assert m['TP'] == 0 and m['mAP50'] > 0.99


def test_top1_and_tie_break():
    dets = [pred('a', [5, 0, 9, 9], .9), pred('a', [1, 0, 9, 9], .9), pred('a', [0, 0, 1, 1], .2)]
    assert select_top1(dets)['bbox_xyxy'] == [1, 0, 9, 9]
    assert select_top1([pred('a', [0, 0, 1, 1], .2)]) is None
    assert sort_detections(dets)[0]['bbox_xyxy'] == [1, 0, 9, 9]
