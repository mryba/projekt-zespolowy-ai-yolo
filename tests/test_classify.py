import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src import classify
from src.config import load_config
from src.type_data import Photo, type_of


def predict(names, values, seen=None):
    def run(picture, **options):
        if seen is not None:
            seen.append((picture, options))
        return [SimpleNamespace(names=names, probs=SimpleNamespace(data=torch.tensor(values)))]
    return SimpleNamespace(predict=run)


@pytest.mark.parametrize(("values", "answer", "best"), [
    ({"metal": 0.49, "drewno": 0.3, "plastik": 0.21}, "do rozpoznania", "metal"),
    ({"metal": 0.5, "drewno": 0.3, "plastik": 0.2}, "metal", "metal"),
    ({"metal": 0.1, "drewno": 0.9}, "drewno", "drewno"),
    ({"metal": 0.5, "drewno": 0.5}, "do rozpoznania", "metal, drewno"),
    ({"metal": 0.4, "drewno": 0.4, "plastik": 0.2}, "do rozpoznania", "metal, drewno"),
])
def test_answer_uses_threshold_and_ties(values, answer, best):
    result = classify.choose(values, 0.5)
    assert (result.odpowiedz, result.najlepsza, result.pewnosc) == (answer, best, max(values.values()))


def test_empty_probabilities_are_rejected():
    with pytest.raises(ValueError):
        classify.choose({}, 0.5)


def test_object_type_is_read_by_name_not_position():
    seen = []
    model = predict({0: "3", 1: "0", 2: "1", 3: "2", 4: "4"}, [0.8, 0.05, 0.05, 0.05, 0.05], seen)
    image, box = np.full((720, 3840, 3), 90, np.uint8), (100, 100, 120, 110)
    first = classify.classify_object(model, image, box, load_config())
    assert first.odpowiedz == "plastik"
    assert classify.classify_object(model, image, box, load_config()) == first
    assert seen[0][0].shape == (64, 64, 3)
    assert seen[0][1]["imgsz"] == 128


def test_wrong_box_stops_before_model():
    seen = []
    with pytest.raises(ValueError, match="[Rr]amk"):
        classify.classify_object(predict({}, [], seen), np.zeros((720, 3840, 3), np.uint8), (5, 5, 5, 9), load_config())
    assert not seen


def test_settings_digest_ignores_only_switch():
    cfg, other = load_config(), load_config()
    other["classify"]["enabled"] = False
    assert classify.settings_digest(cfg) == classify.settings_digest(other)
    other["classify"]["epochs"] += 1
    assert classify.settings_digest(cfg) != classify.settings_digest(other)
    assert classify.settings_digest(cfg) != classify.settings_digest({**cfg, "seed": 1})


def test_model_is_ready_only_for_same_data_settings_and_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(classify, "ROOT", tmp_path)
    cfg = load_config()
    folder = classify.model_dir(cfg, "demo")
    assert folder == tmp_path / "runs/typy_demo"
    assert classify.model_info(cfg, "demo", "dane") is None
    (folder / "weights").mkdir(parents=True)
    (folder / "weights/last.pt").write_bytes(b"wagi")
    assert classify.model_info(cfg, "demo", "dane") is None
    info = {"dane_sha256": "dane", "ustawienia_sha256": classify.settings_digest(cfg),
            "model_sha256": classify.file_digest(folder / "weights/last.pt"), "trafnosc_nauki": 1.0}
    (folder / "model.json").write_text(json.dumps(info), encoding="utf-8")
    assert classify.model_info(cfg, "demo", "dane") == info
    assert classify.model_info(cfg, "demo", "inne") is None
    (folder / "weights/last.pt").write_bytes(b"inne")
    assert classify.model_info(cfg, "demo", "dane") is None


SCENES = {"S1": ["FOD-01"], "S2": ["FOD-20", "FOD-21", "FOD-02"], "S3": ["FOD-03", "FOD-04"],
          "S4": ["FOD-03", "FOD-04"], "S5": ["FOD-05"], "S6": ["FOD-06", "FOD-07"]}


def photos():
    boxes = [(100, 100, 120, 110), (400, 100, 420, 110), (700, 100, 720, 110)]
    return {(s, v): Photo(s, v, np.zeros((300, 1280, 3), np.uint8), boxes[:len(o)], o)
            for s, o in SCENES.items() for v in ("4k", "stream")}


def evaluate(monkeypatch, answer):
    cfg = load_config()
    names = list(cfg["classify"]["types"])
    monkeypatch.setattr(classify, "drone_photos", lambda cfg: photos())

    def load(path):
        number = path.parents[1].name.split("_")[-1]
        name = answer(cfg, number)
        values = [0.2] * 5 if name is None else [float(n == name) for n in names]
        return predict({i: str(i) for i in range(5)}, values)
    monkeypatch.setattr(classify, "load_model", load)
    table = classify.evaluate_types(cfg)
    return table, classify.summarize_types(cfg, table)


def test_every_object_is_answered_by_its_own_model(monkeypatch):
    asked = []
    table, summary = evaluate(monkeypatch, lambda cfg, number: asked.append(number) or type_of(cfg, number))
    assert sorted(asked) == ["FOD-01", "FOD-02", "FOD-03", "FOD-04", "FOD-05", "FOD-06", "FOD-07", "FOD-20", "FOD-21"]
    assert table.columns.tolist() == ["zdjecie", "wersja", "scena", "przedmiot", "typ", "odpowiedz", "najlepsza",
                                      "pewnosc", "wynik", "punkty"]
    assert len(table) == 22 and (table.wynik == "poprawna").all()
    assert set(table[table.przedmiot.isin(["FOD-03", "FOD-04"])].punkty) == {0.5}
    assert summary.wersja.tolist() == ["4k", "stream"]
    assert summary.przedmiotow.tolist() == summary.punkty.tolist() == [9, 9]
    assert summary.poprawne.tolist() == [11, 11]
    assert summary.wniosek.tolist() == ["lepszy", ""]


def test_always_plastic_equals_guessing(monkeypatch):
    _, summary = evaluate(monkeypatch, lambda cfg, number: "plastik")
    assert summary.punkty.tolist() == summary.punkty_zgadywania.tolist() == [3, 3]
    assert summary.bledne.tolist() == [8, 8]
    assert summary.wniosek[0] == "brak przewagi"


def test_unrecognized_gives_no_points_and_is_not_an_error(monkeypatch):
    table, summary = evaluate(monkeypatch, lambda cfg, number: None)
    assert set(table.wynik) == {"do rozpoznania"}
    assert summary[["punkty", "poprawne", "bledne"]].to_numpy().sum() == 0
    assert summary.do_rozpoznania.tolist() == [11, 11]


@pytest.mark.parametrize(("points", "verdict"), [(0, "brak przewagi"), (3, "brak przewagi"), (3.5, "nierozstrzygniety"),
                                                 (4.5, "nierozstrzygniety"), (5, "lepszy"), (9, "lepszy")])
def test_verdict_limits(points, verdict):
    assert classify.verdict(points) == verdict


def test_versions_are_counted_separately(monkeypatch):
    table, _ = evaluate(monkeypatch, type_of)
    table.loc[table.wersja == "stream", ["odpowiedz", "wynik", "punkty"]] = ["metal", "bledna", 0]
    summary = classify.summarize_types(load_config(), table)
    assert summary.punkty.tolist() == [9, 0]
