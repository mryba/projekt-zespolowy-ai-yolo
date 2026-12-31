import copy

import cv2
import numpy as np
import pandas as pd
import pytest

from src import augment, data

OFF = {"brightness": 0, "contrast": 0, "noise": 0, "blur": 0, "rotate": 0, "zoom": 0}
LABEL = "0 0.05 0.5 0.05 0.1\n0 0.7 0.7 0.05 0.05\n"


def scene_image(width, height, seed=0):
    image = np.random.default_rng(seed).integers(100, 140, (height, width, 3), dtype=np.uint8)
    for x, y, w, h in ((0.05, 0.5, 0.05, 0.1), (0.7, 0.7, 0.05, 0.05)):
        image[round((y - h / 2) * height):round((y + h / 2) * height),
              round((x - w / 2) * width):round((x + w / 2) * width)] = 255
    return image


@pytest.fixture
def project(tmp_path, monkeypatch):
    for module in (augment, data):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    rows = ["scena,karta,wariant,plik,zbior,obiektow"]
    (tmp_path / "labels").mkdir()
    for scene, split in (("S1", "train"), ("S5", "train"), ("S2", "val"), ("S6", "test")):
        for variant, width, height in (("4k", 400, 300), ("stream", 200, 150)):
            name = f"{scene}_{variant}"
            rows.append(f"{scene},K,{variant},x.jpg,{split},2")
            for kind in ("images", "labels"):
                (tmp_path / "dataset" / kind / split).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(tmp_path / "dataset/images" / split / f"{name}.jpg"), scene_image(width, height))
            for path in (tmp_path / "labels", tmp_path / "dataset/labels" / split):
                (path / f"{name}.txt").write_text(LABEL, encoding="utf-8")
    (tmp_path / "labels" / "sceny.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    scene = {"scale": 1.55, "shadow": [3, -4], "blur": 0.5}
    return {"seed": 42,
            "paths": {"labels": "labels", "scenes": "labels/sceny.csv", "dataset": "dataset",
                      "variants": "warianty", "results": "results", "source_materials": "materials"},
            "augment": {"variants": 3, "brightness": 0.2, "contrast": 0.3, "noise": 6, "blur": 0.8, "rotate": 2,
                        "zoom": 0.2, "pastes": 2, "edge": 10, "min_size": 5, "ruler_scale": 10, "gain": 1.4,
                        "shadow_opacity": 0.85, "gap": 12,
                        "forbidden": [], "scenes": {"S1": scene, "S5": {**scene, "shadow": None}}}}


def settings(**changes):
    return {**OFF, **changes}


def draw(image, boxes, options, seed=1):
    height, width = image.shape[:2]
    return augment.draw_changes(np.random.default_rng(seed), boxes, width, height, options)


def test_zero_strength_keeps_image_and_boxes():
    image, boxes = scene_image(400, 300), [(10, 135, 30, 165)]
    changes = draw(image, boxes, settings())
    changed, moved = augment.apply_changes(image, boxes, changes, np.random.default_rng(1))
    assert np.array_equal(changed, image)
    assert moved == boxes


@pytest.mark.parametrize("option", [{"brightness": 0.5}, {"contrast": 0.5}, {"noise": 20}, {"blur": 3},
                                    {"rotate": 5}, {"zoom": 0.3}])
def test_each_change_works_alone(option):
    image, boxes = scene_image(400, 300), [(150, 135, 170, 165)]
    changes = draw(image, boxes, settings(**option))
    changed, moved = augment.apply_changes(image, boxes, changes, np.random.default_rng(1))
    assert changed.shape == image.shape and changed.dtype == np.uint8
    assert not np.array_equal(changed, image)
    assert (moved != boxes) == bool({"rotate", "zoom"} & set(option))


def test_strong_changes_stay_in_range():
    image = np.zeros((60, 60, 3), np.uint8)
    image[:, 30:] = 255
    changes = augment.Changes(brightness=1.9, contrast=1.9, noise=50, blur=0)
    changed, _ = augment.apply_changes(image, [], changes, np.random.default_rng(1))
    assert changed[:, :30].mean() < 30 and changed[:, 30:].mean() > 240


@pytest.mark.parametrize("seed", range(12))
def test_box_follows_object_after_geometry(seed):
    image = np.full((300, 400, 3), 100, np.uint8)
    boxes = [(10, 140, 42, 152), (300, 200, 312, 233)]
    for x1, y1, x2, y2 in boxes:
        image[y1:y2, x1:x2] = 255
    changes = draw(image, boxes, settings(rotate=2, zoom=0.2), seed)
    changed, moved = augment.apply_changes(image, boxes, changes, np.random.default_rng(1))
    for x1, y1, x2, y2 in moved:
        left, top = int(x1) - 4, int(y1) - 4
        ys, xs = np.nonzero(changed[max(top, 0):int(y2) + 5, max(left, 0):int(x2) + 5, 0] > 177)
        found = (xs.min() + max(left, 0), ys.min() + max(top, 0), xs.max() + 1 + max(left, 0), ys.max() + 1 + max(top, 0))
        outward = (found[0] - x1, found[1] - y1, x2 - found[2], y2 - found[3])
        assert min(outward) >= -1 and max(outward) <= 1.5


@pytest.mark.parametrize("seed", range(12))
def test_geometry_leaves_no_empty_corners_and_keeps_edge_object(seed):
    image, boxes = np.full((216, 384, 3), 200, np.uint8), [(16, 100, 19, 103), (268, 172, 274, 175)]
    changes = draw(image, boxes, settings(rotate=2, zoom=0.2), seed)
    corners = augment.transform_points(np.linalg.inv(np.vstack([changes.matrix, [0, 0, 1]]))[:2],
                                       [(0, 0), (384, 0), (0, 216), (384, 216)])
    assert corners.min() >= -1e-6
    assert corners[:, 0].max() <= 384 + 1e-6 and corners[:, 1].max() <= 216 + 1e-6
    _, moved = augment.apply_changes(image, boxes, changes, np.random.default_rng(1))
    assert all(x1 >= 0 and y1 >= 0 and x2 <= 384 and y2 <= 216 for x1, y1, x2, y2 in moved)


def test_impossible_crop_is_reported():
    boxes = [(0, 0, 3, 3), (397, 297, 400, 300)]
    with pytest.raises(ValueError, match="kadr"):
        draw(np.zeros((300, 400, 3), np.uint8), boxes, settings(rotate=2, zoom=0.2))


def folder(tmp_path, name="przeksztalcenia"):
    return tmp_path / "warianty" / name


def test_set_has_three_variants_per_training_image(project, tmp_path):
    augment.build_set(project, "przeksztalcenia")
    names = {f"{s}_{v}_w{n}" for s in ("S1", "S5") for v in ("4k", "stream") for n in (1, 2, 3)}
    assert {p.stem for p in folder(tmp_path).glob("images/*.jpg")} == names
    assert {p.stem for p in folder(tmp_path).glob("labels/*.txt")} == names
    for path in folder(tmp_path).glob("labels/*.txt"):
        assert len(data.read_yolo_labels(path, 400, 300)) == 2
    table = pd.read_csv(folder(tmp_path) / "warianty.csv")
    assert list(table) == ["wariant", "zrodlo", "obrot", "powiekszenie", "jasnosc", "kontrast", "rozmycie", "szum",
                           "wklejone", "pominiete"]
    assert set(table["wariant"]) == names
    assert set(table["zrodlo"]) == {"S1_4k", "S1_stream", "S5_4k", "S5_stream"}


def test_set_is_repeatable_and_depends_on_seed(project, tmp_path):
    digests = []
    for seed in (42, 42, 7):
        project["seed"] = seed
        augment.build_set(project, "przeksztalcenia")
        digests.append((folder(tmp_path) / "zestaw.sha256").read_text(encoding="utf-8"))
    assert digests[0] == digests[1] != digests[2]


def test_set_leaves_dataset_unchanged(project, tmp_path):
    before = {p: p.read_bytes() for p in (tmp_path / "dataset").rglob("*") if p.is_file()}
    augment.build_set(project, "przeksztalcenia")
    assert {p: p.read_bytes() for p in (tmp_path / "dataset").rglob("*") if p.is_file()} == before


def break_project(project, tmp_path, change):
    options = project["augment"]
    if change == "validation scene":
        options["scenes"]["S2"] = options["scenes"]["S1"]
    elif change == "scene without scale":
        del options["scenes"]["S5"]
    elif change == "missing image":
        (tmp_path / "dataset/images/train/S5_stream.jpg").unlink()
    elif change == "old labels":
        (tmp_path / "labels/S5_stream.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    else:
        options.update(change)


@pytest.mark.parametrize(("change", "message"), [
    ("validation scene", "S2"), ("scene without scale", "S5"), ("missing image", "S5_stream.jpg"),
    ("old labels", "S5_stream"), ({"variants": 0}, "variants"), ({"variants": 1.5}, "variants"),
    ({"contrast": 0.95}, "contrast"), ({"noise": -1}, "noise"), ({"rotate": "duzo"}, "rotate"),
])
def test_invalid_input_keeps_previous_set(project, tmp_path, change, message):
    augment.build_set(project, "przeksztalcenia")
    before = {p: p.read_bytes() for p in (tmp_path / "warianty").rglob("*") if p.is_file()}
    broken = copy.deepcopy(project)
    break_project(broken, tmp_path, change)
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        augment.build_set(broken, "przeksztalcenia")
    assert {p: p.read_bytes() for p in (tmp_path / "warianty").rglob("*") if p.is_file()} == before


def test_unknown_set_is_rejected(project):
    with pytest.raises(ValueError, match="inny"):
        augment.build_set(project, "inny")


def test_approval_follows_set_content(project, tmp_path):
    with pytest.raises(FileNotFoundError, match="warianty"):
        augment.approve_set(project, "przeksztalcenia")
    augment.build_set(project, "przeksztalcenia")
    with pytest.raises(ValueError, match="zatwierdz"):
        augment.approved_digest(project, "przeksztalcenia")
    augment.approve_set(project, "przeksztalcenia")
    assert len(augment.approved_digest(project, "przeksztalcenia")) == 64
    next(folder(tmp_path).glob("labels/*.txt")).write_text("", encoding="utf-8")
    for action in (augment.approved_digest, augment.approve_set):
        with pytest.raises(ValueError, match="zmieni"):
            action(project, "przeksztalcenia")
    augment.build_set(project, "przeksztalcenia")
    with pytest.raises(ValueError, match="zatwierdz"):
        augment.approved_digest(project, "przeksztalcenia")


def test_preview_shows_every_source_with_boxes(project, tmp_path):
    augment.build_set(project, "przeksztalcenia")
    paths = augment.preview_set(project, "przeksztalcenia")
    assert {p.name for p in paths} == {f"przeksztalcenia_{n}.png" for n in ("S1_4k", "S1_stream", "S5_4k", "S5_stream")}
    for path in paths:
        image = cv2.imread(str(path)).astype(int)
        assert ((image[..., 2] > 200) & (image[..., 0] < 60) & (image[..., 1] < 60)).any()


GREEN = (40, 200, 40)
FILES = {"FOD-08": (400, 40), "FOD-10": (200, 200), "FOD-14": (300, 200)}


def outline(width, height):
    return f"100,100 {100 + width},100 {100 + width},{100 + height} 100,{100 + height}"


def write_cutouts(tmp_path, rows):
    pd.DataFrame(rows, columns=["przedmiot", "plik", "obrys", "otwory"]).to_csv(tmp_path / "labels/wycinki.csv", index=False)


@pytest.fixture
def cutouts(project, tmp_path):
    (tmp_path / "materials").mkdir()
    rows = []
    for number, (width, height) in FILES.items():
        image = np.full((400, 600, 3), 30, np.uint8)
        image[100:100 + height, 100:100 + width] = GREEN
        cv2.imwrite(str(tmp_path / "materials" / f"{number}.png"), image)
        rows.append([number, f"{number}.png", outline(width, height), ""])
    write_cutouts(tmp_path, rows)
    (tmp_path / "labels/przeglad.csv").write_text(
        "zdjecie,przedmiot\nS1_4k,FOD-01 wydruk\nS2_4k,FOD-20 butelka\nS6_4k,FOD-06 pasek\n", encoding="utf-8")
    for scene in project["augment"]["scenes"].values():
        scene.update(scale=9.6, blur=0)
    return project


def green(image):
    image = image.astype(int)
    return (image[..., 1] - image[..., 2] > 60) & (image[..., 1] - image[..., 0] > 60)


def test_cutouts_are_loaded_with_holes(cutouts, tmp_path):
    write_cutouts(tmp_path, [["FOD-10", "FOD-10.png", outline(200, 200), "150,150 250,150 250,250 150,250"]])
    loaded = augment.load_cutouts(cutouts)
    assert list(loaded) == ["FOD-10"]
    mask = loaded["FOD-10"].mask
    assert mask.max() == 1
    assert mask.sum() == pytest.approx(200 * 200 - 100 * 100, rel=0.03)


@pytest.mark.parametrize(("row", "message"), [
    (["FOD-10", "FOD-10.png", "100,100 300,100", ""], "3 punkt"),
    (["FOD-10", "FOD-10.png", "100,100 300,abc 100,300", ""], "liczb"),
    (["FOD-10", "FOD-10.png", "100,100 300 100,300", ""], "liczb"),
    (["FOD-10", "FOD-10.png", "100,100 900,100 100,300", ""], "poza"),
    (["FOD-10", "FOD-10.png", "100,100 200,100 300,100", ""], "pole"),
    (["FOD-10", "FOD-10.png", outline(200, 200), "150,150 250,150"], "3 punkt"),
    (["FOD-10", "brak.png", outline(200, 200), ""], "brak.png"),
    (["FOD-08", "FOD-10.png", outline(200, 200), ""], "FOD-08"),
    (["FOD-99", "FOD-10.png", outline(200, 200), ""], "FOD-99"),
    (["FOD-06", "FOD-10.png", outline(200, 200), ""], "FOD-06"),
    (["FOD-20", "FOD-10.png", outline(200, 200), ""], "FOD-20"),
])
def test_invalid_cutout_is_reported(cutouts, tmp_path, row, message):
    cutouts["augment"]["forbidden"] = ["FOD-99"]
    write_cutouts(tmp_path, [["FOD-08", "FOD-08.png", outline(400, 40), ""], row])
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        augment.load_cutouts(cutouts)


def test_missing_cutout_list_is_reported(cutouts, tmp_path):
    (tmp_path / "labels/wycinki.csv").unlink()
    with pytest.raises(FileNotFoundError, match="wycinki.csv"):
        augment.build_set(cutouts, "wklejki")
    assert not (tmp_path / "warianty/wklejki").exists()


@pytest.mark.parametrize("scale", [2.0, 1.0, 0.5])
@pytest.mark.parametrize("angle", [0, 30, 90])
def test_pasted_size_follows_ruler_and_scene_scale(cutouts, scale, angle):
    patch = augment.render_cutout(augment.load_cutouts(cutouts)["FOD-14"], scale / 10, angle, 0)
    radians = np.radians(angle)
    width = 30 * scale * np.cos(radians) + 20 * scale * np.sin(radians)
    height = 30 * scale * np.sin(radians) + 20 * scale * np.cos(radians)
    x1, y1, x2, y2 = patch.box
    assert x2 - x1 == pytest.approx(width, abs=2)
    assert y2 - y1 == pytest.approx(height, abs=2)


@pytest.mark.parametrize("shadow", [(8, -10), (-8, 10), None])
def test_box_covers_object_without_shadow(cutouts, shadow):
    image = np.full((300, 400, 3), 128, np.uint8)
    patch = augment.render_cutout(augment.load_cutouts(cutouts)["FOD-14"], 0.2, 0, 0)
    pasted, box = augment.paste(image, patch, 150, 120, shadow, 1.0, 0.85)
    ys, xs = np.nonzero(green(pasted))
    assert np.abs(np.array(box) - (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)).max() <= 1
    dark = pasted.astype(int).max(axis=2) < 80
    if shadow is None:
        assert not dark.any()
        return
    dark_y, dark_x = np.nonzero(dark)
    assert np.sign(dark_x.mean() - xs.mean()) == np.sign(shadow[0])
    assert np.sign(dark_y.mean() - ys.mean()) == np.sign(shadow[1])


def overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def test_pasted_set_keeps_changes_and_places_objects_apart(cutouts, tmp_path):
    augment.build_set(cutouts, "przeksztalcenia")
    augment.build_set(cutouts, "wklejki")
    plain, pasted = (pd.read_csv(folder(tmp_path, n) / "warianty.csv", keep_default_na=False) for n in augment.SETS)
    columns = [c for c in plain if c not in ("wklejone", "pominiete")]
    assert plain[columns].equals(pasted[columns])
    assert not plain["wklejone"].any()
    counts = pasted["wklejone"].str.split().explode().value_counts()
    assert pasted["wklejone"].str.split().map(lambda names: len(set(names))).eq(2).all()
    for name in pasted["wariant"]:
        paths = [folder(tmp_path, n) / "labels" / f"{name}.txt" for n in augment.SETS]
        width, height = (400, 300) if "4k" in name else (200, 150)
        first, second = (data.read_yolo_labels(p, width, height) for p in paths)
        assert second[:2] == pytest.approx(first)
        assert len(second) == 4
        assert not any(overlap(a, b) for i, a in enumerate(second) for b in second[i + 1:])
    assert set(counts.index) == set(FILES)


def test_objects_are_spread_evenly(cutouts, tmp_path):
    cutouts["augment"]["min_size"] = 1
    augment.build_set(cutouts, "wklejki")
    table = pd.read_csv(folder(tmp_path, "wklejki") / "warianty.csv", keep_default_na=False)
    counts = table["wklejone"].str.split().explode().value_counts()
    assert counts.max() - counts.min() <= 1
    assert not table["pominiete"].any()


def test_too_small_object_is_replaced_and_recorded(cutouts, tmp_path):
    cutouts["augment"]["min_size"] = 15
    augment.build_set(cutouts, "wklejki")
    table = pd.read_csv(folder(tmp_path, "wklejki") / "warianty.csv", keep_default_na=False).set_index("wariant")
    small = table[table.index.str.contains("stream")]
    assert small["pominiete"].str.contains("FOD-10").any()
    assert not small["wklejone"].str.contains("FOD-10").any()
    assert table["wklejone"].str.contains("FOD-10").any()


@pytest.mark.parametrize(("change", "message"), [
    ({"min_size": 1000}, "min_size"), ({"edge": 5000}, "miejsca"), ({"pastes": 0}, "pastes"),
    ({"ruler_scale": 0}, "ruler_scale"), ({"gain": -1}, "gain"),
    ({"shadow_opacity": 1.5}, "shadow_opacity"), ({"shadow_opacity": -0.1}, "shadow_opacity"), ({"gap": -1}, "gap"),
])
def test_impossible_paste_leaves_no_set(cutouts, tmp_path, change, message):
    cutouts["augment"].update(change)
    with pytest.raises(ValueError, match=message):
        augment.build_set(cutouts, "wklejki")
    assert not list((tmp_path / "warianty").glob("*"))


def test_pasted_objects_keep_margin_from_edge(cutouts, tmp_path):
    cutouts["augment"].update(settings(), edge=600)
    augment.build_set(cutouts, "wklejki")
    for path in folder(tmp_path, "wklejki").glob("labels/*4k*.txt"):
        for x1, y1, x2, y2 in data.read_yolo_labels(path, 400, 300)[2:]:
            assert min(x1, y1, 400 - x2, 300 - y2) >= 62


def test_pasted_set_is_repeatable(cutouts, tmp_path):
    digests = []
    for _ in range(2):
        augment.build_set(cutouts, "wklejki")
        digests.append((folder(tmp_path, "wklejki") / "zestaw.sha256").read_text(encoding="utf-8"))
    assert digests[0] == digests[1]


def test_cutout_preview_shows_objects(cutouts):
    image = cv2.imread(str(augment.preview_cutouts(cutouts)))
    assert green(image).any()


def test_outlines_are_read_from_given_file(cutouts, tmp_path):
    (tmp_path / "labels/wycinki.csv").rename(tmp_path / "labels/inne.csv")
    loaded = augment.read_cutouts(cutouts, tmp_path / "labels/inne.csv", set())
    assert list(loaded) == list(FILES)
    with pytest.raises(ValueError, match="FOD-08"):
        augment.read_cutouts(cutouts, tmp_path / "labels/inne.csv", {"FOD-08"})
