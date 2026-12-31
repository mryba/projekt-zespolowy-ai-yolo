import cv2
import numpy as np
import pandas as pd
import pytest

from src import experiment
from src.detect import Detection
from src.experiment import final_evaluation, select_threshold, sweep_confidence

CFG = {"paths": {"labels": "labels"}, "detect": {"iou_threshold": 0.5}}
HIT = (40, 30, 60, 70)
MISS = (0, 0, 10, 10)


@pytest.fixture
def images(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "ROOT", tmp_path)
    (tmp_path / "labels").mkdir()
    paths = []
    for name in ("S2_4k", "S2_stream"):
        paths.append(tmp_path / f"{name}.jpg")
        cv2.imwrite(str(paths[-1]), np.zeros((100, 100, 3), np.uint8))
        (tmp_path / "labels" / f"{name}.txt").write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    return paths


def fake_detector(monkeypatch, detections):
    calls = []

    def detect(model, image, name, conf, cfg):
        calls.append((model, name, conf))
        return [Detection(name, *box, c) for box, c in detections.get((model, name), []) if c >= conf]

    monkeypatch.setattr(experiment, "detect_tiled", detect)
    return calls


def test_sweep_sums_both_variants(images, monkeypatch):
    fake_detector(monkeypatch, {("m", "S2_4k.jpg"): [(HIT, 0.6), (MISS, 0.3)],
                                ("m", "S2_stream.jpg"): [(HIT, 0.2)]})
    table = sweep_confidence("m", images, [0.1, 0.5], CFG)
    assert table[["prog", "TP", "FP", "FN", "scen", "obiektow"]].values.tolist() == [
        [0.1, 2, 1, 0, 1, 1], [0.5, 1, 0, 1, 1, 1]]
    assert table["recall"].tolist() == [1.0, 0.5]


def test_sweep_includes_detection_equal_to_threshold(images, monkeypatch):
    fake_detector(monkeypatch, {("m", "S2_4k.jpg"): [(HIT, 0.5)]})
    assert sweep_confidence("m", images, [0.1, 0.5], CFG)["TP"].tolist() == [1, 1]


@pytest.mark.parametrize(("rows", "expected"), [
    ([(0.1, 2, 9, 0), (0.5, 1, 0, 1)], 0.1),
    ([(0.1, 2, 3, 0), (0.25, 2, 1, 0), (0.5, 1, 0, 1)], 0.25),
    ([(0.1, 2, 1, 0), (0.25, 2, 1, 0), (0.5, 1, 0, 1)], 0.25),
    ([(0.1, 2000, 2, 0), (0.25, 2000, 1, 0), (0.5, 1, 0, 1999)], 0.25),
    ([(0.1, 0, 4, 2), (0.5, 0, 0, 2)], None),
])
def test_select_threshold(rows, expected):
    table = pd.DataFrame(rows, columns=["prog", "TP", "FP", "FN"])
    assert select_threshold(table) == expected


def test_final_evaluation_treats_models_equally(images, monkeypatch):
    calls = fake_detector(monkeypatch, {("tuned", "S2_4k.jpg"): [(HIT, 0.3), (MISS, 0.2)],
                                        ("base", "S2_4k.jpg"): [(MISS, 0.9)]})
    table = final_evaluation({"douczony": "tuned", "bazowy": "base"}, images, 0.25, CFG)
    assert table[["zdjecie", "model"]].values.tolist() == [
        ["S2_4k.jpg", "douczony"], ["S2_4k.jpg", "bazowy"],
        ["S2_stream.jpg", "douczony"], ["S2_stream.jpg", "bazowy"]]
    assert table["prog"].unique().tolist() == [0.25]
    assert table[["wykryc", "TP", "FP", "FN"]].values.tolist() == [[1, 1, 0, 0], [1, 0, 1, 1], [0, 0, 0, 1], [0, 0, 0, 1]]
    assert table[["scen", "obiektow"]].drop_duplicates().values.tolist() == [[1, 1]]
    assert {name for m, name, _ in calls if m == "tuned"} == {name for m, name, _ in calls if m == "base"}
    assert {conf for _, _, conf in calls} == {0.25}


def run(name, tp, fp, fn, threshold=0.5):
    return {"zestaw": name, "prog": threshold if tp else None, "val_TP": tp, "val_FP": fp, "val_FN": fn}


@pytest.mark.parametrize(("transformed", "pasted", "expected"), [
    ((4, 0, 2), (5, 9, 1), "wklejki"),
    ((4, 1, 2), (4, 0, 2), "wklejki"),
    ((4, 0, 2), (4, 0, 2), "przeksztalcenia"),
    ((1, 0, 5), (2, 0, 4), "wklejki"),
    ((0, 0, 6), (1, 8, 5), "wklejki"),
    ((1, 8, 5), (0, 0, 6), "przeksztalcenia"),
    ((0, 0, 6), (0, 3, 6), None),
])
def test_compare_runs_selects_set_with_variants(transformed, pasted, expected):
    table = experiment.compare_runs([run("brak", 6, 0, 0), run("przeksztalcenia", *transformed), run("wklejki", *pasted)])
    assert table.loc[table["wybrany"], "zestaw"].tolist() == ([expected] if expected else [])


def test_compare_runs_works_without_pasted_set():
    table = experiment.compare_runs([run("brak", 6, 0, 0), run("przeksztalcenia", 3, 0, 3)])
    assert table["wybrany"].tolist() == [False, True]
    assert table["val_recall"].tolist() == [1.0, 0.5]
