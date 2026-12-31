import json
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from src import augment, classify, data, detect, experiment, pipeline, type_data
from src.config import load_config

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

    def train(model, data_yaml, cfg, schedule=None):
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


@pytest.fixture
def sets(project, monkeypatch):
    project["paths"]["variants"] = "warianty"
    project["augment"] = {"run_prefix": "aug", "steps": 480}
    return project


@pytest.mark.parametrize(("name", "run", "tiles"), [
    ("brak", "run", "tiles"),
    ("przeksztalcenia", "aug_przeksztalcenia", "tiles_przeksztalcenia"),
    ("wklejki", "aug_wklejki", "tiles_wklejki"),
])
def test_set_selects_run_and_tiles(sets, monkeypatch, name, run, tiles):
    seen = []
    monkeypatch.setitem(pipeline.STEPS, "prog", seen.append)
    monkeypatch.setattr(sys, "argv", ["pipeline", "prog", "--zestaw", name])
    pipeline.main()
    assert seen[0]["train"]["name"] == run
    assert seen[0]["paths"]["tiles"] == tiles
    assert sets["train"]["name"] == "run"


@pytest.mark.parametrize("arguments", [["prog", "--zestaw", "inny"], ["wszystko", "--zestaw", "wklejki"]])
def test_wrong_set_is_refused(sets, monkeypatch, arguments):
    for name in pipeline.STEPS:
        monkeypatch.setitem(pipeline.STEPS, name, lambda cfg: pytest.fail("krok nie powinien ruszyć"))
    monkeypatch.setattr(sys, "argv", ["pipeline", *arguments])
    with pytest.raises(SystemExit) as error:
        pipeline.main()
    assert error.value.code != 0


@pytest.mark.parametrize("step", ["warianty", "zatwierdz"])
def test_variant_steps_need_a_set(sets, monkeypatch, step):
    monkeypatch.setattr(sys, "argv", ["pipeline", step])
    with pytest.raises(SystemExit, match="zestaw"):
        pipeline.main()


@pytest.mark.parametrize("step", ["warianty", "zatwierdz"])
def test_variant_steps_refuse_finished_run(sets, monkeypatch, tmp_path, step):
    path = tmp_path / "results/aug_wklejki/ocena_koncowa.csv"
    path.parent.mkdir(parents=True)
    path.write_text("wynik", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["pipeline", step, "--zestaw", "wklejki"])
    with pytest.raises(SystemExit, match="ocena_koncowa.csv"):
        pipeline.main()


def test_approving_missing_set_is_refused(sets, monkeypatch, tmp_path):
    monkeypatch.setattr(augment, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["pipeline", "zatwierdz", "--zestaw", "wklejki"])
    with pytest.raises(SystemExit, match="warianty"):
        pipeline.main()


@pytest.mark.parametrize(("steps", "expected"), [
    (12, {"epochs": 40, "patience": 20, "close_mosaic": 10, "warmup_epochs": 3.0}),
    (48, {"epochs": 10, "patience": 5, "close_mosaic": 3, "warmup_epochs": 0.75}),
    (86, {"epochs": 6, "patience": 3, "close_mosaic": 2, "warmup_epochs": 0.45}),
    (5000, {"epochs": 1, "patience": 1, "close_mosaic": 0, "warmup_epochs": 0.075}),
])
def test_schedule_keeps_training_length(steps, expected):
    cfg = {"train": {"epochs": 40, "patience": 20}, "augment": {"steps": 480}}
    assert detect.training_schedule(steps, cfg) == pytest.approx(expected)


def make_run(cfg, tmp_path, name, found=1, false=0, brightness=1.0):
    """Zatwierdzony zestaw, kafelki, wagi i dobrany próg dla jednego przebiegu."""
    run_cfg = pipeline.use_set(cfg, name)
    run = run_cfg["train"]["name"]
    if name != "brak":
        folder = tmp_path / "warianty" / name
        for kind in ("images", "labels"):
            (folder / kind).mkdir(parents=True, exist_ok=True)
        (folder / "images/S1_4k_w1.jpg").write_bytes(name.encode())
        (folder / "labels/S1_4k_w1.txt").write_text(LABEL, encoding="utf-8")
        pd.DataFrame([{"wariant": "S1_4k_w1", "zrodlo": "S1_4k", "obrot": 0, "powiekszenie": 1, "jasnosc": brightness,
                       "kontrast": 1, "rozmycie": 0, "szum": 0,
                       "wklejone": "FOD-08 FOD-14" if name == "wklejki" else "", "pominiete": ""}]
                     ).to_csv(folder / "warianty.csv", index=False)
        (folder / "zestaw.sha256").write_text(augment.set_digest(folder) + "\n", encoding="utf-8")
        augment.approve_set(cfg, name)
    tiles = tmp_path / run_cfg["paths"]["tiles"] / "images/train"
    tiles.mkdir(parents=True, exist_ok=True)
    for number in range(9):
        (tiles / f"{number}.jpg").write_bytes(b"")
    (tiles.parents[1] / "etykiety.sha256").write_text(pipeline.data_digest(run_cfg) + "\n", encoding="utf-8")
    weights = tmp_path / "runs" / run / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    (weights / "best.pt").write_bytes(name.encode())
    (weights / "etykiety.sha256").write_text(pipeline.data_digest(run_cfg) + "\n", encoding="utf-8")
    (weights.parent / "results.csv").write_text("epoch\n1\n2\n3\n", encoding="utf-8")
    results = tmp_path / "results" / run
    results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"prog": 0.1, "TP": found, "FP": 9, "FN": 2 - found}, {"prog": 0.5, "TP": found, "FP": false,
                                                                         "FN": 2 - found}]
                 ).to_csv(results / "prog_walidacja.csv", index=False)
    if found:
        (results / "prog.json").write_text(json.dumps(
            {"prog": 0.5, "model_sha256": pipeline.file_digest(weights / "best.pt")}), encoding="utf-8")
    return run_cfg


@pytest.fixture
def runs(sets, monkeypatch, tmp_path):
    monkeypatch.setattr(augment, "ROOT", tmp_path)
    sets["train"].update(epochs=40, patience=20, batch=8)
    sets["augment"].update(steps=80, forbidden=[])
    (tmp_path / "labels/przeglad.csv").write_text("zdjecie,przedmiot\nS1_4k,FOD-01 wydruk\n", encoding="utf-8")
    make_run(sets, tmp_path, "brak")
    return sets


def comparison(tmp_path):
    return pd.read_csv(tmp_path / "results/porownanie_wariantow.csv")


def test_comparison_describes_runs(runs, tmp_path):
    make_run(runs, tmp_path, "przeksztalcenia")
    pipeline.run_comparison(runs)
    assert comparison(tmp_path)["zestaw"].tolist() == ["brak", "przeksztalcenia"]
    make_run(runs, tmp_path, "wklejki", found=2)
    pipeline.run_comparison(runs)
    table = comparison(tmp_path).set_index("zestaw")
    assert table["wybrany"].tolist() == [False, False, True]
    assert table["zdjec"].tolist() == [2, 3, 3]
    assert table["scen"].tolist() == [1, 1, 1]
    assert table["przedmiotow"].tolist() == [1, 1, 3]
    assert table["kafelkow"].tolist() == [9, 9, 9]
    assert table["krokow_plan"].tolist() == [80, 80, 80]
    assert table["krokow_wykonane"].tolist() == [6, 6, 6]
    assert table.loc["wklejki", "val_recall"] == 1.0


@pytest.mark.parametrize(("change", "message"), [
    ("no baseline", "prog_walidacja.csv"), ("no set", "przeksztalcenia"), ("untrained set", "aug_wklejki"),
    ("different changes", "przekszta"), ("new weights", "innych wag"),
])
def test_comparison_refuses_incomplete_or_unequal_runs(runs, tmp_path, change, message):
    make_run(runs, tmp_path, "przeksztalcenia")
    make_run(runs, tmp_path, "wklejki", brightness=1.2 if change == "different changes" else 1.0)
    if change == "no baseline":
        (tmp_path / "results/run/prog_walidacja.csv").unlink()
    elif change == "no set":
        for path in (tmp_path / "warianty/przeksztalcenia").glob("*.*"):
            path.unlink()
    elif change == "untrained set":
        (tmp_path / "runs/aug_wklejki/weights/best.pt").unlink()
    elif change == "new weights":
        (tmp_path / "runs/aug_wklejki/weights/best.pt").write_bytes(b"inne")
    with pytest.raises((FileNotFoundError, ValueError), match=message):
        pipeline.run_comparison(runs)
    assert not (tmp_path / "results/porownanie_wariantow.csv").exists()


@pytest.mark.parametrize("step", ["run_tiles", "run_training"])
@pytest.mark.parametrize("change", ["not approved", "changed"])
def test_unapproved_set_stops_tiles_and_training(runs, monkeypatch, tmp_path, step, change):
    cfg = make_run(runs, tmp_path, "wklejki")
    folder = tmp_path / "warianty/wklejki"
    if change == "changed":
        (folder / "labels/S1_4k_w1.txt").write_text("", encoding="utf-8")
    else:
        (folder / "zatwierdzone.sha256").unlink()
    monkeypatch.setattr(pipeline, "make_tiles", lambda *a: pytest.fail("kafelki nie powinny powstać"))
    forbid_model(monkeypatch)
    with pytest.raises(ValueError, match="zatwierdz|zmieni"):
        getattr(pipeline, step)(cfg)


@pytest.mark.parametrize("name", ["brak", "wklejki"])
def test_training_uses_schedule_only_for_sets(runs, monkeypatch, tmp_path, name):
    cfg, seen = make_run(runs, tmp_path, name), []

    def train(model, data_yaml, cfg, schedule=None):
        seen.append(schedule)
        return tmp_path / "runs" / cfg["train"]["name"] / "weights/best.pt"

    monkeypatch.setattr(pipeline, "train", train)
    pipeline.run_training(cfg)
    assert seen == [None if name == "brak" else detect.training_schedule(2, cfg)]


@pytest.mark.parametrize(("change", "message"), [
    ("no comparison", "porownanie"), ("not selected", "wybrany"), ("outdated comparison", "nieaktualne"), ("other finished", "aug_przeksztalcenia"),
])
def test_final_evaluation_only_for_selected_set(runs, detections, monkeypatch, tmp_path, change, message):
    make_run(runs, tmp_path, "przeksztalcenia", found=2 if change == "not selected" else 1)
    cfg = make_run(runs, tmp_path, "wklejki", found=1 if change == "not selected" else 2)
    if change != "no comparison":
        pipeline.run_comparison(runs)
    if change == "other finished":
        (tmp_path / "results/aug_przeksztalcenia/ocena_koncowa.csv").write_text("wynik", encoding="utf-8")
    if change == "outdated comparison":
        make_run(runs, tmp_path, "przeksztalcenia", found=2)
    forbid_model(monkeypatch)
    with pytest.raises((FileNotFoundError, FileExistsError, ValueError), match=message):
        pipeline.run_final(cfg)
    assert not (tmp_path / "results/aug_wklejki/ocena_koncowa.csv").exists()


def test_comparison_after_final_evaluation_adds_test_scores(runs, detections, tmp_path):
    make_run(runs, tmp_path, "przeksztalcenia", found=2)
    cfg = make_run(runs, tmp_path, "wklejki")
    pipeline.run_comparison(runs)
    before = comparison(tmp_path)
    assert "test_4k_TP" not in before or before["test_4k_TP"].isna().all()
    pipeline.run_final(pipeline.use_set(runs, "przeksztalcenia"))
    pipeline.run_comparison(runs)
    after = comparison(tmp_path).set_index("zestaw")
    assert after["wybrany"].tolist() == before["wybrany"].tolist()
    assert after.loc["przeksztalcenia", "test_4k_TP"] == 1
    assert after.loc["przeksztalcenia", "test_stream_recall"] == 1.0
    assert pd.isna(after.loc["wklejki", "test_4k_TP"])
    make_run(runs, tmp_path, "wklejki", found=2, false=0)
    (tmp_path / "results/aug_przeksztalcenia/prog_walidacja.csv").write_text("prog,TP,FP,FN\n0.5,1,0,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Ocena"):
        pipeline.run_comparison(runs)


def test_comparison_refuses_set_option(runs):
    with pytest.raises(ValueError, match="zestaw"):
        pipeline.run_comparison(pipeline.use_set(runs, "wklejki"))


def test_cutouts_step_reports_missing_list(runs, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pipeline", "wycinki"])
    with pytest.raises(SystemExit, match="wycinki.csv"):
        pipeline.main()


NAMES = ["FOD-01", "demo"]


@pytest.fixture
def types(project, tmp_path, monkeypatch):
    for module in (classify, type_data):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    settings = load_config()
    project.update(classify=settings["classify"], augment=settings["augment"], seed=42)
    project["paths"]["types"] = "typy"
    (tmp_path / "typy/obrazki").mkdir(parents=True)
    (tmp_path / "typy/obrazki/a.png").write_bytes(b"obraz")
    (tmp_path / "typy/obrazki.csv").write_text("plik\na.png\n", encoding="utf-8")
    (tmp_path / "typy/zestaw.sha256").write_text(type_data.examples_digest(tmp_path / "typy") + "\n", encoding="utf-8")
    monkeypatch.setattr(pipeline, "model_names", lambda cfg: NAMES)
    trained = []

    def train(cfg, name, digest):
        trained.append(name)
        folder = classify.model_dir(cfg, name)
        (folder / "weights").mkdir(parents=True, exist_ok=True)
        (folder / "weights/last.pt").write_bytes(name.encode())
        (folder / "obrazki.csv").write_text("plik,przedmiot\na.png,FOD-08\n", encoding="utf-8")
        return classify.save_model_info(cfg, name, digest, 1.0)
    monkeypatch.setattr(pipeline, "train_type_model", train)
    return SimpleNamespace(cfg=project, trained=trained)


def close_types(tmp_path):
    path = tmp_path / "results/typy/ocena_typow.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("wynik", encoding="utf-8")


def test_type_training_requires_approval(types):
    with pytest.raises(ValueError, match="zatwierdz"):
        pipeline.run_type_training(types.cfg)
    assert not types.trained


def test_type_training_skips_ready_models(types, tmp_path):
    pipeline.run_type_approval(types.cfg)
    pipeline.run_type_training(types.cfg)
    pipeline.run_type_training(types.cfg)
    assert types.trained == NAMES
    classify.model_dir(types.cfg, "demo").joinpath("model.json").unlink()
    pipeline.run_type_training(types.cfg)
    assert types.trained == [*NAMES, "demo"]
    types.cfg["classify"]["epochs"] += 1
    pipeline.run_type_training(types.cfg)
    assert types.trained == [*NAMES, "demo", *NAMES]


def test_type_training_rejects_changed_examples(types, tmp_path):
    pipeline.run_type_approval(types.cfg)
    (tmp_path / "typy/obrazki/a.png").write_bytes(b"inny")
    with pytest.raises(ValueError, match="zmieni"):
        pipeline.run_type_training(types.cfg)
    assert not types.trained


@pytest.mark.parametrize("step", ["typy_dane", "typy_zatwierdz", "typy_trening"])
def test_finished_type_evaluation_closes_steps(types, tmp_path, step):
    close_types(tmp_path)
    with pytest.raises(FileExistsError, match="run_prefix"):
        pipeline.STEPS[step](types.cfg)


@pytest.mark.parametrize("step", ["typy_dane", "typy_zatwierdz", "typy_trening"])
def test_type_steps_refuse_variant_set(types, step):
    with pytest.raises(ValueError, match="zestaw"):
        pipeline.STEPS[step]({**types.cfg, "zestaw": "wklejki"})


def test_interrupted_type_training_is_not_ready(types, monkeypatch):
    pipeline.run_type_approval(types.cfg)

    def fail(cfg, name, digest):
        (classify.model_dir(cfg, name) / "weights").mkdir(parents=True)
        (classify.model_dir(cfg, name) / "weights/last.pt").write_bytes(b"czesc")
        raise KeyboardInterrupt
    monkeypatch.setattr(pipeline, "train_type_model", fail)
    with pytest.raises(KeyboardInterrupt):
        pipeline.run_type_training(types.cfg)
    digest = type_data.approved_examples(types.cfg)
    assert classify.model_info(types.cfg, NAMES[0], digest) is None


def test_weak_type_model_is_reported(types, monkeypatch, capsys):
    pipeline.run_type_approval(types.cfg)

    def weak(cfg, name, digest):
        (classify.model_dir(cfg, name) / "weights").mkdir(parents=True)
        (classify.model_dir(cfg, name) / "weights/last.pt").write_bytes(b"wagi")
        return classify.save_model_info(cfg, name, digest, 0.5)
    monkeypatch.setattr(pipeline, "train_type_model", weak)
    pipeline.run_type_training(types.cfg)
    assert "niedouczon" in capsys.readouterr().out


@pytest.fixture
def trained(types, monkeypatch):
    pipeline.run_type_approval(types.cfg)
    pipeline.run_type_training(types.cfg)
    monkeypatch.setattr(pipeline, "excluded_objects", lambda cfg, name: {"FOD-01"} if name == "FOD-01" else {"FOD-02"})
    types.evaluated = []

    def evaluate(cfg):
        types.evaluated.append(1)
        return pd.DataFrame([{"zdjecie": f"S1_{v}", "wersja": v, "scena": "S1", "przedmiot": "FOD-01", "typ": "plastik",
                              "odpowiedz": "metal", "najlepsza": "metal", "pewnosc": 0.9, "wynik": "bledna", "punkty": 0.0}
                             for v in ("4k", "stream")])
    monkeypatch.setattr(pipeline, "evaluate_types", evaluate)
    return types


def test_type_evaluation_runs_once(trained, tmp_path):
    pipeline.run_type_evaluation(trained.cfg)
    saved = {name: (tmp_path / "results/typy" / name).read_bytes() for name in ("ocena_typow.csv", "podsumowanie.csv")}
    with pytest.raises(FileExistsError, match="run_prefix"):
        pipeline.run_type_evaluation(trained.cfg)
    assert trained.evaluated == [1]
    assert all((tmp_path / "results/typy" / name).read_bytes() == content for name, content in saved.items())


def change_examples(cfg, tmp_path):
    (tmp_path / "typy/obrazki/a.png").write_bytes(b"inny")


def weaken(cfg, tmp_path):
    digest = type_data.approved_examples(cfg)
    classify.save_model_info(cfg, "FOD-01", digest, 0.89)


@pytest.mark.parametrize(("change", "message"), [
    (lambda cfg, path: (path / "runs/typy_FOD-01/model.json").unlink(), "FOD-01"),
    (lambda cfg, path: (path / "runs/typy_FOD-01/weights/last.pt").write_bytes(b"x"), "FOD-01"),
    (lambda cfg, path: cfg["classify"].update(threshold=0.4), "FOD-01"),
    (change_examples, "zmieni"),
    (weaken, "niedouczon"),
    (lambda cfg, path: (path / "runs/typy_FOD-01/obrazki.csv").write_text("plik,przedmiot\na.png,FOD-01\n"), "FOD-01"),
    (lambda cfg, path: cfg.update(zestaw="wklejki"), "zestaw"),
])
def test_type_evaluation_checks_models_first(trained, tmp_path, change, message):
    change(trained.cfg, tmp_path)
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        pipeline.run_type_evaluation(trained.cfg)
    assert not trained.evaluated
    assert not (tmp_path / "results/typy").exists()


def test_interrupted_type_evaluation_leaves_no_result(trained, tmp_path, monkeypatch):
    def fail(cfg):
        raise KeyboardInterrupt
    monkeypatch.setattr(pipeline, "evaluate_types", fail)
    with pytest.raises(KeyboardInterrupt):
        pipeline.run_type_evaluation(trained.cfg)
    assert not (tmp_path / "results/typy/ocena_typow.csv").exists()


@pytest.fixture
def demo(trained, detections, tmp_path, monkeypatch):
    pipeline.run_threshold(trained.cfg)
    detections.append((5, 5, 15, 15, 0.7))
    seen = []

    def detect_all(model, image, name, conf, cfg):
        seen.append((model, name, conf))
        return [detect.Detection(name, *d) for d in detections]
    monkeypatch.setattr(pipeline, "detect_tiled", detect_all)
    answers = {0.6: classify.Answer("metal", "metal", 0.8), 0.7: classify.Answer("do rozpoznania", "drewno", 0.4)}
    monkeypatch.setattr(pipeline, "classify_object", lambda model, image, box, cfg: answers[0.6 if box[0] == 40 else 0.7])
    trained.seen, trained.found = seen, detections
    return trained


def demo_table(tmp_path):
    return pd.read_csv(tmp_path / "results/typy/demo_S2.csv", keep_default_na=False)


def test_demo_adds_type_without_changing_detections(demo, tmp_path):
    pipeline.run_type_demo(demo.cfg)
    table = demo_table(tmp_path)
    assert table.status.tolist() == ["rozpoznany", "do rozpoznania"] * 2
    assert table.typ.tolist() == ["metal", ""] * 2
    assert table.najlepsza.tolist() == ["metal", "drewno"] * 2
    assert demo.seen == [("tuned", "S2_4k.jpg", 0.5), ("tuned", "S2_stream.jpg", 0.5)]
    demo.cfg["classify"]["enabled"] = False
    classify.model_dir(demo.cfg, "demo").joinpath("model.json").unlink()
    pipeline.run_type_demo(demo.cfg)
    plain, columns = demo_table(tmp_path), ["zdjecie", "x1", "y1", "x2", "y2", "pewnosc_wykrycia"]
    assert plain[columns].equals(table[columns])
    assert set(plain.status) == {"wykryty"} and set(plain.typ) == set(plain.najlepsza) == {""}
    assert (tmp_path / "results/podglad_typow/demo_S2_4k.jpg").is_file()


def test_demo_works_after_evaluation_and_without_detections(demo, tmp_path):
    pipeline.run_type_evaluation(demo.cfg)
    demo.found.clear()
    pipeline.run_type_demo(demo.cfg)
    table = demo_table(tmp_path)
    assert table.empty and "status" in table.columns


@pytest.mark.parametrize(("change", "message"), [
    (lambda cfg, path: (path / "runs/typy_demo/model.json").unlink(), "demo"),
    (lambda cfg, path: (path / "runs/run/weights/best.pt").unlink(), "best.pt"),
    (lambda cfg, path: (path / "results/run/prog.json").unlink(), "prog"),
    (lambda cfg, path: cfg.update(zestaw="wklejki"), "zestaw"),
])
def test_demo_requires_models_and_threshold(demo, tmp_path, change, message):
    change(demo.cfg, tmp_path)
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        pipeline.run_type_demo(demo.cfg)
    assert not demo.seen
