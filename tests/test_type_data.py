import copy
import re

import cv2
import numpy as np
import pandas as pd
import pytest

from src import augment, data, type_data
from src.config import ROOT, load_config

SCENES = {"S1": ["FOD-01"], "S2": ["FOD-20", "FOD-21", "FOD-02"], "S3": ["FOD-03", "FOD-04"],
          "S4": ["FOD-03", "FOD-04"], "S5": ["FOD-05"], "S6": ["FOD-06", "FOD-07"]}
SPLITS = {"S2": "val", "S6": "test"}
OLD = ["FOD-01", "FOD-03", "FOD-04", "FOD-05", "FOD-08", "FOD-09", "FOD-10", "FOD-13"]
NEW = ["FOD-02", "FOD-06", "FOD-07", "FOD-19", "FOD-20", "FOD-21"]
CENTERS = [(0.2, 0.5), (0.5, 0.5), (0.8, 0.5)]


@pytest.fixture
def project(tmp_path, monkeypatch):
    for module in (augment, data, type_data):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    (tmp_path / "labels").mkdir()
    (tmp_path / "materials").mkdir()
    scenes, review = ["scena,karta,wariant,plik,zbior,obiektow"], ["zdjecie,obiekt,przedmiot"]
    for scene, objects in SCENES.items():
        split = SPLITS.get(scene, "train")
        folder = tmp_path / "dataset/images" / split
        folder.mkdir(parents=True, exist_ok=True)
        for variant, width in (("4k", 1920), ("stream", 640)):
            name, height = f"{scene}_{variant}", width // 2
            scenes.append(f"{scene},K,{variant},x.jpg,{split},{len(objects)}")
            image = np.full((height, width, 3), 120, np.uint8)
            label = ""
            for number, (item, (x, y)) in enumerate(zip(objects, CENTERS), 1):
                review.append(f"{name},{number},{item} opis")
                label += f"0 {x} {y} 0.01 0.02\n"
                cv2.rectangle(image, (round((x - 0.005) * width), round((y - 0.01) * height)),
                              (round((x + 0.005) * width) - 1, round((y + 0.01) * height) - 1), (0, 0, 255), -1)
            cv2.imwrite(str(folder / f"{name}.jpg"), image)
            (tmp_path / "labels" / f"{name}.txt").write_text(label, encoding="utf-8")
    (tmp_path / "labels/sceny.csv").write_text("\n".join(scenes) + "\n", encoding="utf-8")
    (tmp_path / "labels/przeglad.csv").write_text("\n".join(review) + "\n", encoding="utf-8")
    picture = np.full((300, 300, 3), 30, np.uint8)
    picture[50:250, 50:250] = (0, 200, 0)
    for number in OLD + NEW:
        cv2.imwrite(str(tmp_path / "materials" / f"{number}.png"), picture)
    write_outlines(tmp_path, "wycinki.csv", OLD)
    write_outlines(tmp_path, "wycinki_typy.csv", NEW)
    cfg = copy.deepcopy(load_config())
    cfg["paths"].update(labels="labels", scenes="labels/sceny.csv", dataset="dataset", results="results",
                        source_materials="materials", types="typy", runs="runs")
    cfg["augment"].update(edge=80, ruler_scale=20)
    cfg["classify"].update(per_object=16, per_type=8, drone_copies=2,
                           skip=["FOD-11", "FOD-12", "FOD-14", "FOD-15", "FOD-16", "FOD-17", "FOD-18", "FOD-22"])
    return cfg


def write_outlines(tmp_path, name, numbers):
    pd.DataFrame([[n, f"{n}.png", "50,50 250,50 250,250 50,250", ""] for n in numbers],
                 columns=["przedmiot", "plik", "obrys", "otwory"]).to_csv(tmp_path / "labels" / name, index=False)


def test_project_types_match_requirements():
    cfg = load_config()
    type_data.check_settings(cfg)
    text = (ROOT / "docs/wymagania.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| (\d) \| (\w+)[^|]*\| (FOD-[^|]*)\|$", text, re.M)
    assert [name for _, name, _ in rows] == list(cfg["classify"]["types"])
    for _, name, numbers in rows:
        assert [f"FOD-{n}" for n in re.findall(r"\d+", numbers)] == cfg["classify"]["types"][name]


@pytest.mark.parametrize(("change", "message"), [
    (lambda t: t["metal"].append("FOD-04"), "FOD-04"),
    (lambda t: t["metal"].remove("FOD-05"), "FOD-05"),
    (lambda t: t["metal"].append("FOD-23"), "FOD-23"),
])
def test_wrong_types_are_reported(change, message):
    cfg = load_config()
    change(cfg["classify"]["types"])
    with pytest.raises(ValueError, match=message):
        type_data.check_settings(cfg)


@pytest.mark.parametrize(("field", "value"), [
    ("threshold", -0.1), ("threshold", 1.1), ("threshold", "0.5"), ("threshold", float("nan")), ("window", 0),
    ("imgsz", 100), ("imgsz", 0), ("epochs", 0), ("epochs", 1.5), ("batch", 0), ("per_object", 0), ("per_object", 12),
    ("per_type", 0), ("drone_copies", 0), ("shift", -1), ("min_size", 0), ("min_fit", 1.1), ("enabled", "tak"),
    ("skip", ["FOD-99"]), ("same_object", [["FOD-19", "FOD-99"]]),
])
def test_wrong_setting_is_reported(field, value):
    cfg = load_config()
    cfg["classify"][field] = value
    with pytest.raises(ValueError, match=field):
        type_data.check_settings(cfg)


@pytest.mark.parametrize("tone", [{"gain": 0, "power": 1}, {"gain": 1, "power": 0}, {"gain": "2", "power": 1},
                                  {"gain": float("nan"), "power": 1}, {"gain": 1, "power": float("inf")}])
def test_wrong_tone_is_reported(tone):
    cfg = load_config()
    cfg["classify"]["tone"] = tone
    with pytest.raises(ValueError, match="tone"):
        type_data.check_settings(cfg)


def test_tone_darkens_dark_and_keeps_white():
    image = np.uint8([[[0, 64, 128], [192, 230, 255]]])
    result = type_data.correct_tone(augment.Cutout(image, np.ones((1, 2), np.uint8)), {"gain": 1.5, "power": 2})
    assert result.image.reshape(-1).tolist() == [0, 24, 96, 217, 255, 255]
    assert image.reshape(-1).tolist() == [0, 64, 128, 192, 230, 255]


def test_neutral_tone_changes_nothing():
    image = np.arange(255, dtype=np.uint8).reshape(5, 17, 3)
    result = type_data.correct_tone(augment.Cutout(image, np.ones((5, 17), np.uint8)), {"gain": 1, "power": 1})
    assert (result.image == image).all()


def test_pasted_examples_use_tone_instead_of_augment_gain(project, tmp_path):
    def brightness():
        type_data.build_examples(project)
        files = table(tmp_path).query("zrodlo == 'wklejka' and wariant == '4k' and scena == 'S1'").plik
        return np.mean([cv2.imread(str(tmp_path / "typy/obrazki" / f))[..., 1].max() for f in files])
    project["augment"].update(brightness=0, contrast=0, noise=0)
    project["classify"]["tone"] = {"gain": 1, "power": 1}
    neutral, digest = brightness(), (tmp_path / "typy/zestaw.sha256").read_text()
    project["augment"]["gain"] = 3
    assert brightness() == neutral and (tmp_path / "typy/zestaw.sha256").read_text() == digest
    project["classify"]["tone"] = {"gain": 1, "power": 2}
    assert brightness() < neutral - 20


def test_unknown_object_has_no_type():
    with pytest.raises(ValueError, match="FOD-99"):
        type_data.type_of(load_config(), "FOD-99")


def marked(width, height, box):
    image = np.full((height, width, 3), 50, np.uint8)
    image[box[1]:box[3], box[0]:box[2]] = 250
    return image


def center(picture):
    ys, xs = np.nonzero(picture[..., 0] > 150)
    return (xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2


def test_window_is_centered_and_keeps_scale():
    cfg = load_config()
    box = (600, 300, 624, 312)
    picture = type_data.window(marked(3840, 720, box), box, cfg)
    assert picture.shape == (64, 64, 3)
    assert center(picture) == pytest.approx((32, 32), abs=0.6)
    assert (picture[..., 0] > 150).sum() == 24 * 12


def test_window_has_same_scale_on_stream():
    cfg = load_config()
    box = (200, 100, 208, 104)
    picture = type_data.window(marked(1280, 240, box), box, cfg)
    assert picture.shape == (64, 64, 3)
    assert center(picture) == pytest.approx((32, 32), abs=2)
    assert (picture[..., 0] > 150).sum() == pytest.approx(24 * 12, rel=0.25)


def test_window_grows_for_large_object():
    cfg = load_config()
    box = (500, 200, 628, 232)
    picture = type_data.window(marked(3840, 720, box), box, cfg)
    assert picture.shape == (64, 64, 3)
    assert (picture[32, :, 0] > 150).all()


@pytest.mark.parametrize("box", [(0, 0, 10, 10), (3830, 700, 3840, 720), (-20, -20, 10, 10), (3835, 715, 3900, 800)])
def test_window_at_edge_has_full_size(box):
    assert type_data.window(np.full((720, 3840, 3), 90, np.uint8), box, load_config()).min() == 90


@pytest.mark.parametrize("box", [(10, 10, 10, 20), (20, 10, 10, 20), (-30, 10, -5, 20), (3840, 10, 3850, 20),
                                 (10, 720, 20, 730), (float("nan"), 10, 20, 20)])
def test_wrong_box_is_rejected(box):
    with pytest.raises(ValueError, match="[Rr]amk"):
        type_data.window(np.zeros((720, 3840, 3), np.uint8), box, load_config())


def table(tmp_path):
    return pd.read_csv(tmp_path / "typy/obrazki.csv")


def test_examples_cover_every_object(project, tmp_path):
    type_data.build_examples(project)
    rows = table(tmp_path)
    pasted, drone = rows[rows.zrodlo == "wklejka"], rows[rows.zrodlo == "dron"]
    assert pasted.groupby("przedmiot").size().to_dict() == dict.fromkeys(sorted(OLD + NEW), 16)
    assert set(pasted.groupby(["przedmiot", "scena", "wariant"]).size()) == {2}
    assert set(pasted.scena) == set(project["augment"]["scenes"])
    assert len(drone) == 22 * 2
    assert (rows.kategoria == [type_data.type_of(project, n) for n in rows.przedmiot]).all()
    files = {path.name for path in (tmp_path / "typy/obrazki").glob("*.png")}
    assert files == set(rows.plik) and len(files) == len(rows)
    assert cv2.imread(str(tmp_path / "typy/obrazki" / rows.plik[0])).shape == (64, 64, 3)


def test_pasted_example_shows_only_its_object(project, tmp_path):
    type_data.build_examples(project)
    for row in table(tmp_path).itertuples():
        picture = cv2.imread(str(tmp_path / "typy/obrazki" / row.plik)).astype(int)
        red, green = (picture[..., 2] - picture[..., 1] > 60).any(), (picture[..., 1] - picture[..., 2] > 60).any()
        assert (red, green) == ((False, True) if row.zrodlo == "wklejka" else (True, False)), row.plik


def test_examples_are_repeatable_and_depend_on_seed(project, tmp_path):
    type_data.build_examples(project)
    first = (tmp_path / "typy/zestaw.sha256").read_text()
    type_data.build_examples(project)
    assert (tmp_path / "typy/zestaw.sha256").read_text() == first
    type_data.build_examples({**project, "seed": 7})
    assert (tmp_path / "typy/zestaw.sha256").read_text() != first


def test_object_too_small_on_stream_uses_4k(project, tmp_path):
    project["augment"]["ruler_scale"] = 60
    project["classify"]["min_size"] = 2
    type_data.build_examples(project)
    pasted = table(tmp_path).query("zrodlo == 'wklejka'")
    assert set(pasted.wariant) == {"4k"}
    assert set(pasted.groupby(["przedmiot", "scena"]).size()) == {4}


@pytest.mark.parametrize(("change", "message"), [
    (lambda cfg, path: write_outlines(path, "wycinki_typy.csv", [*NEW, "FOD-01"]), "FOD-01"),
    (lambda cfg, path: write_outlines(path, "wycinki_typy.csv", NEW[1:]), "FOD-02"),
    (lambda cfg, path: (path / "labels/wycinki_typy.csv").unlink(), "wycinki_typy.csv"),
    (lambda cfg, path: (path / "materials/FOD-06.png").unlink(), "FOD-06.png"),
    (lambda cfg, path: (path / "dataset/images/test/S6_4k.jpg").unlink(), "S6_4k"),
    (lambda cfg, path: (path / "labels/S6_4k.txt").write_text("0 0.5 0.5 0.1 0.1\n"), "S6_4k"),
    (lambda cfg, path: cfg["augment"].update(ruler_scale=100000), "min_size"),
])
def test_failed_build_keeps_previous_examples(project, tmp_path, change, message):
    type_data.build_examples(project)
    before = (tmp_path / "typy/zestaw.sha256").read_text()
    change(project, tmp_path)
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        type_data.build_examples(project)
    assert (tmp_path / "typy/zestaw.sha256").read_text() == before
    assert [p.name for p in tmp_path.glob("typy*")] == ["typy"]


def test_approval_follows_content(project, tmp_path):
    with pytest.raises(FileNotFoundError, match="typy_dane"):
        type_data.approve_examples(project)
    type_data.build_examples(project)
    with pytest.raises(ValueError, match="zatwierdz"):
        type_data.approved_examples(project)
    type_data.approve_examples(project)
    assert len(type_data.approved_examples(project)) == 64
    next((tmp_path / "typy/obrazki").glob("*.png")).write_bytes(b"x")
    with pytest.raises(ValueError, match="zmieni"):
        type_data.approved_examples(project)
    type_data.build_examples(project)
    with pytest.raises(ValueError, match="zatwierdz"):
        type_data.approved_examples(project)


def test_models_cover_evaluated_objects(project):
    assert type_data.model_names(project) == ["FOD-01", "FOD-02", "FOD-03", "FOD-04", "FOD-05", "FOD-06", "FOD-07",
                                              "FOD-20", "FOD-21", "demo"]


@pytest.mark.parametrize(("model", "excluded", "scenes"), [
    ("FOD-20", {"FOD-19", "FOD-20"}, set()), ("FOD-03", {"FOD-03"}, {"S3", "S4"}), ("FOD-05", {"FOD-05"}, {"S5"}),
    ("FOD-07", {"FOD-07"}, set()), ("demo", {"FOD-02", "FOD-19", "FOD-20", "FOD-21"}, set()),
])
def test_training_set_leaves_object_out(project, tmp_path, model, excluded, scenes):
    type_data.build_examples(project)
    rows = type_data.training_set(project, model)
    assert not set(rows.przedmiot) & excluded
    assert not set(rows[rows.zrodlo == "wklejka"].scena) & scenes
    assert rows.groupby("kategoria").size().to_dict() == dict.fromkeys(project["classify"]["types"], 8)
    pasted = rows[rows.zrodlo == "wklejka"].groupby(["kategoria", "przedmiot"]).size()
    assert (pasted.groupby("kategoria").agg(lambda s: s.max() - s.min()) <= 1).all()


def test_unknown_model_is_rejected(project):
    with pytest.raises(ValueError, match="FOD-08"):
        type_data.excluded_objects(project, "FOD-08")


def test_type_without_examples_is_reported(project):
    project["classify"]["skip"].append("FOD-07")
    write_numbers = [n for n in NEW if n != "FOD-07"]
    write_outlines(type_data.ROOT, "wycinki_typy.csv", write_numbers)
    type_data.build_examples(project)
    examples = pd.read_csv(type_data.ROOT / "typy/obrazki.csv")
    examples[examples.przedmiot != "FOD-07"].to_csv(type_data.ROOT / "typy/obrazki.csv", index=False)
    with pytest.raises(ValueError, match="kamień"):
        type_data.training_set(project, "FOD-04")


def test_too_few_examples_are_reported(project):
    type_data.build_examples(project)
    project["classify"]["per_type"] = 1000
    with pytest.raises(ValueError, match="per_type"):
        type_data.training_set(project, "demo")


def test_training_folders_use_type_numbers(project, tmp_path):
    type_data.build_examples(project)
    type_data.write_training_set(project, "FOD-01", tmp_path / "dane")
    for number, name in enumerate(project["classify"]["types"]):
        train = {p.name for p in (tmp_path / "dane/train" / str(number)).iterdir()}
        val = {p.name for p in (tmp_path / "dane/val" / str(number)).iterdir()}
        assert len(train) == 8 and len(val) == 2 and val <= train
        assert all(type_data.type_of(project, file[:6]) == name for file in train)


def test_preview_shows_cutouts_and_every_object(project, tmp_path):
    type_data.build_examples(project)
    paths = type_data.preview_examples(project)
    assert [p.name for p in paths] == ["nowe_wycinki.png", *(f"{name}.png" for name in ("metal", "kamien", "drewno", "plastik", "material"))]
    assert all(cv2.imread(str(p)) is not None for p in paths)
