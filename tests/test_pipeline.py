import json
import sys

import cv2
import numpy as np
import pandas as pd
import pytest

from src import data, detect, experiment, pipeline

LABEL = "0 0.5 0.5 0.2 0.4\n"


@pytest.fixture
def project(tmp_path, monkeypatch):
    for module in (data, detect, experiment, pipeline):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    cfg = {"paths": {"labels": "labels", "scenes": "labels/sceny.csv", "dataset": "dataset", "tiles": "tiles",
                     "runs": "runs", "results": "results"},
           "detect": {"model": "base.pt", "iou_threshold": 0.5}, "train": {"name": "run"},
           "experiment": {"conf_sweep": [0.1, 0.5]}}
    rows = ["scena,karta,wariant,plik,zbior,obiektow"]
    (tmp_path / "labels").mkdir()
    for scene, split in (("S1", "train"), ("S2", "val"), ("S6", "test")):
        for variant in ("4k", "stream"):
            name = f"{scene}_{variant}"
            rows.append(f"{scene},K,{variant},x.jpg,{split},1")
            (tmp_path / "labels" / f"{name}.txt").write_text(LABEL, encoding="utf-8")
            folder = tmp_path / "dataset" / "images" / split
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / f"{name}.jpg"), np.zeros((100, 100, 3), np.uint8))
    (tmp_path / "labels" / "sceny.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    weights = tmp_path / "runs" / "run" / "weights"
    weights.mkdir(parents=True)
    (weights / "best.pt").write_bytes(b"weights")
    (weights / "etykiety.sha256").write_text(data.labels_digest(cfg) + "\n", encoding="utf-8")
    monkeypatch.setattr(pipeline, "load_config", lambda: cfg)
    monkeypatch.setattr(pipeline, "load_model", lambda name: "base" if str(name) == "base.pt" else "tuned")
    return cfg


@pytest.fixture
def detections(monkeypatch):
    found = [(40, 30, 60, 70, 0.6)]
    monkeypatch.setattr(experiment, "detect_tiled", lambda model, image, name, conf, cfg: [
        detect.Detection(name, *d) for d in found if d[4] >= conf])
    return found


def forbid_model(monkeypatch):
    def fail(name):
        raise AssertionError("model nie powinien się ładować")
    monkeypatch.setattr(pipeline, "load_model", fail)


def remove_images(tmp_path, split):
    for path in (tmp_path / "dataset" / "images" / split).glob("*"):
        path.unlink()
    (tmp_path / "dataset" / "images" / split).rmdir()


def finish(tmp_path):
    path = tmp_path / "results" / "run" / "ocena_koncowa.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("wynik", encoding="utf-8")
    return path


def test_threshold_does_not_need_test_split(project, detections, tmp_path):
    remove_images(tmp_path, "test")
    for name in ("S6_4k", "S6_stream"):
        (tmp_path / "labels" / f"{name}.txt").unlink()
    pipeline.run_threshold(project)
    saved = json.loads((tmp_path / "results/run/prog.json").read_text(encoding="utf-8"))
    assert saved["prog"] == 0.5
    assert len(saved["model_sha256"]) == 64
    assert len(pd.read_csv(tmp_path / "results/run/prog_walidacja.csv")) == 2


def test_threshold_is_repeatable(project, detections, tmp_path):
    outputs = []
    for _ in range(2):
        pipeline.run_threshold(project)
        outputs.append([(tmp_path / "results/run" / n).read_bytes() for n in ("prog.json", "prog_walidacja.csv")])
    assert outputs[0] == outputs[1]


def test_no_hits_removes_old_threshold(project, detections, tmp_path):
    pipeline.run_threshold(project)
    detections.clear()
    pipeline.run_threshold(project)
    assert not (tmp_path / "results/run/prog.json").exists()
    assert (tmp_path / "results/run/prog_walidacja.csv").exists()


def test_threshold_requires_weights(project, tmp_path):
    (tmp_path / "runs/run/weights/best.pt").unlink()
    with pytest.raises(FileNotFoundError, match="best.pt"):
        pipeline.run_threshold(project)


def test_threshold_requires_validation_images(project, tmp_path):
    remove_images(tmp_path, "val")
    with pytest.raises(FileNotFoundError, match="val"):
        pipeline.run_threshold(project)


@pytest.mark.parametrize("name", ["S1_4k", "S2_stream"])
def test_threshold_rejects_labels_changed_after_training(project, monkeypatch, tmp_path, name):
    (tmp_path / "labels" / f"{name}.txt").write_text("0 0.5 0.5 0.2 0.3\n", encoding="utf-8")
    forbid_model(monkeypatch)
    with pytest.raises(ValueError, match="etykiet"):
        pipeline.run_threshold(project)


@pytest.mark.parametrize("step", ["run_training", "run_threshold"])
def test_finished_run_is_closed(project, monkeypatch, tmp_path, step):
    path = finish(tmp_path)
    forbid_model(monkeypatch)
    with pytest.raises(FileExistsError, match="ocena_koncowa.csv"):
        getattr(pipeline, step)(project)
    assert path.read_text(encoding="utf-8") == "wynik"


def test_training_rejects_outdated_tiles(project, monkeypatch, tmp_path):
    (tmp_path / "tiles").mkdir()
    (tmp_path / "tiles" / "etykiety.sha256").write_text("stara\n", encoding="utf-8")
    forbid_model(monkeypatch)
    with pytest.raises(ValueError, match="kafelk"):
        pipeline.run_training(project)


def test_training_saves_labels_digest(project, monkeypatch, tmp_path):
    (tmp_path / "tiles").mkdir()
    digest = data.labels_digest(project)
    (tmp_path / "tiles" / "etykiety.sha256").write_text(digest + "\n", encoding="utf-8")
    saved = tmp_path / "runs/run/weights/etykiety.sha256"

    def train(model, data_yaml, cfg):
        assert not saved.exists()
        return tmp_path / "runs/run/weights/best.pt"

    monkeypatch.setattr(pipeline, "train", train)
    pipeline.run_training(project)
    assert saved.read_text(encoding="utf-8").strip() == digest


def test_all_steps_skip_final_evaluation(project, monkeypatch):
    called = []
    for name in pipeline.STEPS:
        monkeypatch.setitem(pipeline.STEPS, name, lambda cfg, n=name: called.append(n))
    monkeypatch.setattr(sys, "argv", ["pipeline", "wszystko"])
    pipeline.main()
    assert called == ["zbior", "kafelki", "trening", "prog"]


def test_error_ends_with_message(project, monkeypatch, tmp_path):
    finish(tmp_path)
    monkeypatch.setattr(sys, "argv", ["pipeline", "prog"])
    with pytest.raises(SystemExit) as error:
        pipeline.main()
    assert "ocena_koncowa.csv" in str(error.value)


def test_final_evaluation_runs_once(project, detections, monkeypatch, tmp_path):
    pipeline.run_threshold(project)
    pipeline.run_final(project)
    path = tmp_path / "results/run/ocena_koncowa.csv"
    table = pd.read_csv(path)
    assert len(table) == 4
    assert table["prog"].unique().tolist() == [0.5]
    before = path.read_bytes()
    forbid_model(monkeypatch)
    with pytest.raises(FileExistsError, match="ocena_koncowa.csv"):
        pipeline.run_final(project)
    assert path.read_bytes() == before


def test_final_evaluation_saves_zero_result(project, detections, tmp_path):
    pipeline.run_threshold(project)
    detections.clear()
    pipeline.run_final(project)
    assert pd.read_csv(tmp_path / "results/run/ocena_koncowa.csv")["TP"].sum() == 0


@pytest.mark.parametrize(("change", "error", "message"), [
    ("weights", FileNotFoundError, "best.pt"),
    ("threshold", FileNotFoundError, "prog.json"),
    ("other_weights", ValueError, "innych wag"),
    ("labels", ValueError, "etykiet"),
    ("images", FileNotFoundError, "test"),
])
def test_final_evaluation_refuses(project, detections, monkeypatch, tmp_path, change, error, message):
    pipeline.run_threshold(project)
    weights = tmp_path / "runs/run/weights/best.pt"
    if change == "weights":
        weights.unlink()
    elif change == "threshold":
        (tmp_path / "results/run/prog.json").unlink()
    elif change == "other_weights":
        weights.write_bytes(b"inne")
    elif change == "labels":
        (tmp_path / "labels/S1_4k.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    else:
        remove_images(tmp_path, "test")
    forbid_model(monkeypatch)
    with pytest.raises(error, match=message):
        pipeline.run_final(project)
    assert not (tmp_path / "results/run/ocena_koncowa.csv").exists()


def test_interrupted_final_evaluation_leaves_no_file(project, detections, monkeypatch, tmp_path):
    pipeline.run_threshold(project)

    def fail(model, image, name, conf, cfg):
        if name == "S6_stream.jpg":
            raise RuntimeError("przerwano")
        return []

    monkeypatch.setattr(experiment, "detect_tiled", fail)
    with pytest.raises(RuntimeError):
        pipeline.run_final(project)
    assert not (tmp_path / "results/run/ocena_koncowa.csv").exists()
