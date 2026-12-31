import pytest

from src.evaluate import iou, localization_metrics, match_boxes, scores


@pytest.mark.parametrize(("tp", "fp", "fn", "expected"), [
    (3, 1, 1, (0.75, 0.75, 0.75)),
    (1, 3, 0, (0.25, 1.0, 0.4)),
    (0, 0, 0, (0.0, 0.0, 0.0)),
    (0, 2, 0, (0.0, 0.0, 0.0)),
    (0, 0, 2, (0.0, 0.0, 0.0)),
])
def test_scores(tp, fp, fn, expected):
    assert tuple(scores(tp, fp, fn).values()) == pytest.approx(expected)


@pytest.mark.parametrize(("box", "expected"), [
    ((0, 0, 10, 10), 1.0),
    ((0, 0, 10, 5), 0.5),
    ((20, 20, 30, 30), 0.0),
    ((10, 0, 20, 10), 0.0),
])
def test_iou(box, expected):
    assert iou((0, 0, 10, 10), box) == pytest.approx(expected)


@pytest.mark.parametrize(("height", "tp"), [(5, 1), (4.99, 0)])
def test_hit_requires_iou_of_half(height, tp):
    result = match_boxes([(0, 0, 10, height)], [(0, 0, 10, 10)], 0.5)
    assert (result["TP"], result["FP"], result["FN"]) == (tp, 1 - tp, 1 - tp)


def test_second_detection_of_same_object_is_false_alarm():
    result = localization_metrics([(0, 0, 10, 10), (0, 0, 10, 9)], [(0, 0, 10, 10)], 0.5)
    assert (result["TP"], result["FP"], result["FN"]) == (1, 1, 0)


def test_no_detections_gives_zero_scores():
    result = localization_metrics([], [(0, 0, 10, 10)], 0.5)
    assert (result["FN"], result["precision"], result["recall"], result["F1"]) == (1, 0, 0, 0)
