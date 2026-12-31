import cv2
import numpy as np
import pytest

from src import data
from src.data import build_dataset, labels_digest, preview_labels, read_yolo_labels


def write_label(tmp_path, text):
    path = tmp_path / "S1_4k.txt"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(("text", "expected"), [
    ("0 0.5 0.5 0.2 0.4\n", [(40, 30, 60, 70)]),
    ("\n0 0.5 0.5 0.2 0.4\n\n", [(40, 30, 60, 70)]),
    ("0 0.1 0.2 0.2 0.4\n", [(0, 0, 20, 40)]),
    ("0 0.9 0.8 0.2 0.4\n", [(80, 60, 100, 100)]),
    ("", []),
])
def test_read_labels_returns_pixel_boxes(tmp_path, text, expected):
    boxes = read_yolo_labels(write_label(tmp_path, text), 100, 100)
    assert len(boxes) == len(expected)
    for box, want in zip(boxes, expected):
        assert box == pytest.approx(want)


@pytest.mark.parametrize("line", [
    "0 0.5 0.5 0.2",
    "0 0.5 0.5 0.2 0.4 0.9",
    "0 0.5 abc 0.2 0.4",
    "0 nan 0.5 0.2 0.4",
    "0 0.5 0.5 inf 0.4",
    "1 0.5 0.5 0.2 0.4",
    "0 0.5 0.5 0 0.4",
    "0 0.5 0.5 0.2 -0.4",
    "0 0.05 0.5 0.2 0.4",
    "0 0.5 0.9 0.2 0.4",
])
def test_read_labels_rejects_invalid_line(tmp_path, line):
    path = write_label(tmp_path, f"0 0.5 0.5 0.2 0.4\n{line}\n")
    with pytest.raises(ValueError, match=r"S1_4k\.txt.*lini\w* 2"):
        read_yolo_labels(path, 100, 100)


def test_read_labels_accepts_rounding_at_edge(tmp_path):
    path = write_label(tmp_path, "0 0.100000 0.5 0.200001 0.4\n")
    assert len(read_yolo_labels(path, 3840, 2160)) == 1


SCENES = [("S1", "4k", 400, 300), ("S1", "stream", 200, 150)]


@pytest.fixture
def preview_project(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    (tmp_path / "materials").mkdir()
    (tmp_path / "labels").mkdir()
    rows = ["scena,karta,wariant,plik,zbior,obiektow"]
    for scene, variant, width, height in SCENES:
        image = np.full((height, width, 3), 120, np.uint8)
        cv2.imwrite(str(tmp_path / "materials" / f"{variant}.jpg"), image)
        (tmp_path / "labels" / f"{scene}_{variant}.txt").write_text(
            "0 0.05 0.05 0.1 0.1\n0 0.5 0.5 0.1 0.1\n0 0.95 0.95 0.1 0.1\n", encoding="utf-8")
        rows.append(f"{scene},FOD_01,{variant},{variant}.jpg,train,3")
    (tmp_path / "labels" / "sceny.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return {"paths": {"source_materials": "materials", "labels": "labels",
                      "scenes": "labels/sceny.csv", "results": "results"},
            "preview": {"margin": 12, "zoom": 4}}


def test_preview_creates_image_per_variant(preview_project):
    paths = preview_labels(preview_project)
    assert [p.name for p in paths] == ["4k.png", "stream.png"]
    for path in paths:
        image = cv2.imread(str(path))
        assert image is not None
        red = (image[..., 2] > 200) & (image[..., 0] < 60) & (image[..., 1] < 60)
        assert red.any()


@pytest.mark.parametrize("missing", ["materials/stream.jpg", "labels/S1_stream.txt"])
def test_preview_missing_file_leaves_no_output(preview_project, tmp_path, missing):
    (tmp_path / missing).unlink()
    with pytest.raises(FileNotFoundError, match=missing.split("/")[1]):
        preview_labels(preview_project)
    assert not list(tmp_path.glob("results/**/*.png"))


def test_preview_reports_invalid_label(preview_project, tmp_path):
    (tmp_path / "labels" / "S1_4k.txt").write_text("0 0.99 0.5 0.1 0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="S1_4k.txt"):
        preview_labels(preview_project)


@pytest.mark.parametrize("missing", ["materials/stream.jpg", "labels/S1_stream.txt"])
def test_build_dataset_keeps_old_dataset_when_file_is_missing(preview_project, tmp_path, missing):
    cfg = {**preview_project, "detect": {"class_names": ["obiekt_obcy"]}}
    cfg["paths"] = {**cfg["paths"], "dataset": "dataset"}
    old = tmp_path / "dataset" / "old.txt"
    old.parent.mkdir()
    old.write_text("old", encoding="utf-8")
    (tmp_path / missing).unlink()
    with pytest.raises(FileNotFoundError, match=f"Brak .*{missing.split('/')[1]}"):
        build_dataset(cfg)
    assert [p.name for p in old.parent.rglob("*")] == ["old.txt"]


def test_build_dataset_copies_images_and_labels(preview_project, tmp_path):
    cfg = {**preview_project, "detect": {"class_names": ["obiekt_obcy"]}}
    cfg["paths"] = {**cfg["paths"], "dataset": "dataset"}
    build_dataset(cfg)
    assert {p.name for p in (tmp_path / "dataset").glob("*/train/*")} == {
        "S1_4k.jpg", "S1_4k.txt", "S1_stream.jpg", "S1_stream.txt"}


def test_missing_label_is_reported_in_polish(preview_project, tmp_path):
    (tmp_path / "labels" / "S1_4k.txt").unlink()
    with pytest.raises(FileNotFoundError, match="Brak etykiety .*S1_4k.txt"):
        labels_digest(preview_project)
    with pytest.raises(FileNotFoundError, match="Brak etykiety .*S1_4k.txt"):
        read_yolo_labels(tmp_path / "labels" / "S1_4k.txt", 100, 100)


@pytest.fixture
def tiles_project(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            (tmp_path / "dataset" / kind / split).mkdir(parents=True)
        image = np.random.default_rng(3).integers(0, 255, (100, 200, 3), dtype=np.uint8)
        cv2.imwrite(str(tmp_path / "dataset/images" / split / f"{split}_4k.jpg"), image)
        (tmp_path / "dataset/labels" / split / f"{split}_4k.txt").write_text("0 0.2 0.5 0.1 0.2\n", encoding="utf-8")
    extra = tmp_path / "warianty"
    for kind in ("images", "labels"):
        (extra / kind).mkdir(parents=True)
    cv2.imwrite(str(extra / "images/train_4k_w1.jpg"), np.full((100, 200, 3), 90, np.uint8))
    (extra / "labels/train_4k_w1.txt").write_text("0 0.8 0.5 0.1 0.2\n", encoding="utf-8")
    return {"seed": 1, "paths": {"dataset": "dataset", "tiles": "tiles"}, "detect": {"class_names": ["obiekt_obcy"]},
            "tiles": {"size": 50, "step": 50, "min_visible": 0.5, "negatives_per_positive": 1}}


def tile_files(tmp_path, split):
    return {p.relative_to(tmp_path / "tiles"): p.read_bytes() for p in (tmp_path / "tiles").glob(f"*/{split}/*")}


def test_variants_are_added_only_to_training_tiles(tiles_project, tmp_path):
    data.make_tiles(tiles_project)
    before = {split: tile_files(tmp_path, split) for split in ("train", "val", "test")}
    plain = (tmp_path / "tiles/etykiety.sha256").read_text(encoding="utf-8")
    data.make_tiles(tiles_project, tmp_path / "warianty", "abc")
    assert tile_files(tmp_path, "val") == before["val"]
    assert tile_files(tmp_path, "test") == before["test"]
    names = [p.name for p in tile_files(tmp_path, "train")]
    assert any(n.startswith("train_4k_w1_") for n in names)
    assert any(n.startswith("train_4k_x") for n in names)
    mixed = (tmp_path / "tiles/etykiety.sha256").read_text(encoding="utf-8")
    data.make_tiles(tiles_project, tmp_path / "warianty", "inna")
    assert len({plain, mixed, (tmp_path / "tiles/etykiety.sha256").read_text(encoding="utf-8")}) == 3
    data.make_tiles(tiles_project)
    assert {split: tile_files(tmp_path, split) for split in before} == before
    assert (tmp_path / "tiles/etykiety.sha256").read_text(encoding="utf-8") == plain


def test_objects_are_read_from_review(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    (tmp_path / "sceny.csv").write_text("scena,wariant,zbior\nS1,4k,train\nS2,4k,val\n", encoding="utf-8")
    (tmp_path / "przeglad.csv").write_text("zdjecie,przedmiot\nS1_4k,FOD-03 karton\nS2_4k,FOD-20 butelka (najpewniej)\n",
                                           encoding="utf-8")
    cfg = {"paths": {"labels": ".", "scenes": "sceny.csv"}}
    assert data.objects_in_splits(cfg, ("train",)) == {"FOD-03"}
    assert data.objects_in_splits(cfg, ("val", "test")) == {"FOD-20"}
