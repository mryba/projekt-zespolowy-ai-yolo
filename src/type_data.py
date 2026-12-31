"""Materiał do nauki rozpoznawania typu: kategorie, okno wokół ramki, obrazki i zestaw dla modelu.

Obrazki powstają w `data/typy/` z przedmiotów wklejonych na zdjęcia pasa i z ramek na zdjęciach z drona.
Nauka może z nich skorzystać dopiero po zatwierdzeniu, a każda późniejsza zmiana unieważnia zgodę.
"""
from __future__ import annotations

import hashlib
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.augment import (FULL_WIDTH, Changes, Cutout, apply_changes, check_options, check_paste_options, cutouts_sheet,
                         draw_changes, find_place, paste, random_generator, read_cutouts, read_image, render_cutout)
from src.config import ROOT
from src.data import load_scenes, objects_in_splits, read_yolo_labels

OBJECTS = [f"FOD-{number:02d}" for number in range(1, 23)]
VARIANTS = ("4k", "stream")
DEMO = "demo"
VAL_STEP = 6
ASCII = str.maketrans("ąćęłńóśźż", "acelnoszz")


@dataclass
class Photo:
    scene: str
    variant: str
    image: np.ndarray
    boxes: list
    objects: list[str]


def check_settings(cfg: dict) -> None:
    """Sprawdza sekcję `classify`. Każdy przedmiot musi mieć dokładnie jedną kategorię."""
    options = cfg["classify"]
    listed = [number for numbers in options["types"].values() for number in numbers]
    for number in sorted(set(listed) | set(OBJECTS)):
        if number not in OBJECTS:
            raise ValueError(f"classify.types: nieznany przedmiot {number}")
        if listed.count(number) != 1:
            raise ValueError(f"classify.types: przedmiot {number} musi mieć dokładnie jedną kategorię")
    if type(options["enabled"]) is not bool:
        raise ValueError("classify.enabled musi mieć wartość true albo false")
    for key in ("imgsz", "epochs", "batch", "per_object", "per_type", "drone_copies"):
        if type(options[key]) is not int or options[key] < 1:
            raise ValueError(f"classify.{key} musi być liczbą całkowitą, co najmniej 1")
    for key, step in (("imgsz", 32), ("per_object", len(VARIANTS) * len(cfg["augment"]["scenes"]))):
        if options[key] % step:
            raise ValueError(f"classify.{key} musi być wielokrotnością {step}")
    for key, limit in (("threshold", 1), ("min_fit", 1), ("shift", math.inf)):
        if type(options[key]) not in (int, float) or not 0 <= options[key] <= limit:
            raise ValueError(f"classify.{key} musi być liczbą od 0" + (f" do {limit}" if limit == 1 else ""))
    positive = {"window": options["window"], "min_size": options["min_size"],
                "tone.gain": options["tone"]["gain"], "tone.power": options["tone"]["power"]}
    for key, value in positive.items():
        if type(value) not in (int, float) or not 0 < value < math.inf:
            raise ValueError(f"classify.{key} musi być liczbą dodatnią")
    for key, numbers in (("skip", options["skip"]), ("same_object", sum(options["same_object"], []))):
        if set(numbers) - set(OBJECTS):
            raise ValueError(f"classify.{key}: nieznany przedmiot {', '.join(sorted(set(numbers) - set(OBJECTS)))}")


def type_of(cfg: dict, number: str) -> str:
    for name, numbers in cfg["classify"]["types"].items():
        if number in numbers:
            return name
    raise ValueError(f"Przedmiot {number} nie ma kategorii w classify.types")


def window(image, box, cfg: dict, shift=(0, 0), full_width: int | None = None):
    """Kwadratowe okno wokół ramki, takie samo przy nauce i rozpoznawaniu.

    Bok i przesunięcie są podane dla zdjęcia o szerokości 3840 px, więc przedmiot ma tę samą skalę
    w wersji 4K i ze strumienia. Gdy zdjęcie jest fragmentem, `full_width` to szerokość całości.
    """
    height, width = image.shape[:2]
    if not np.isfinite(box).all() or box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError(f"Nieprawidłowa ramka {tuple(box)}")
    x1, y1, x2, y2 = max(box[0], 0), max(box[1], 0), min(box[2], width), min(box[3], height)
    if x1 >= x2 or y1 >= y2:
        raise ValueError(f"Ramka {tuple(box)} leży poza zdjęciem")
    size, ratio = cfg["classify"]["window"], (full_width or width) / FULL_WIDTH
    side = max(1, round(size * ratio), math.ceil(max(x2 - x1, y2 - y1)))
    left, top = (round((low + high - side) / 2 + move * ratio) for low, high, move in ((x1, x2, shift[0]), (y1, y2, shift[1])))
    columns, rows = (np.clip(np.arange(start, start + side), 0, limit - 1) for start, limit in ((left, width), (top, height)))
    return cv2.resize(image[np.ix_(rows, columns)], (round(size), round(size)),
                      interpolation=cv2.INTER_AREA if side > size else cv2.INTER_LINEAR)


def types_dir(cfg: dict) -> Path:
    return ROOT / cfg["paths"]["types"]


def drone_photos(cfg: dict) -> dict[tuple[str, str], Photo]:
    """Zdjęcia z drona z ramkami i numerem przedmiotu w każdej ramce."""
    review = pd.read_csv(ROOT / cfg["paths"]["labels"] / "przeglad.csv")
    photos = {}
    for row in load_scenes(cfg):
        name = f"{row['scena']}_{row['wariant']}"
        path = ROOT / cfg["paths"]["dataset"] / "images" / row["zbior"] / f"{name}.jpg"
        if not path.is_file():
            raise FileNotFoundError(f"Brak zdjęcia {path}. Najpierw: python -m src.pipeline zbior")
        image = read_image(path)
        boxes = read_yolo_labels(ROOT / cfg["paths"]["labels"] / f"{name}.txt", image.shape[1], image.shape[0])
        entries = review[review["zdjecie"] == name].sort_values("obiekt")
        if entries["obiekt"].tolist() != list(range(1, len(boxes) + 1)):
            raise ValueError(f"Ramki zdjęcia {name} nie zgadzają się z przeglad.csv")
        photos[row["scena"], row["wariant"]] = Photo(row["scena"], row["wariant"], image, boxes,
                                                     entries["przedmiot"].str.split().str[0].tolist())
    return photos


def new_cutouts(cfg: dict) -> dict:
    return read_cutouts(cfg, ROOT / cfg["paths"]["labels"] / "wycinki_typy.csv", set())


def all_cutouts(cfg: dict) -> dict:
    """Wycinki z obu plików z obrysami, bez przedmiotów z `classify.skip`."""
    first = read_cutouts(cfg, ROOT / cfg["paths"]["labels"] / "wycinki.csv", set())
    second = new_cutouts(cfg)
    if set(first) & set(second):
        raise ValueError(f"Przedmiot w obu plikach z obrysami: {', '.join(sorted(set(first) & set(second)))}")
    cutouts = {number: cutout for number, cutout in sorted({**first, **second}.items())
               if number not in cfg["classify"]["skip"]}
    missing = set(OBJECTS) - set(cfg["classify"]["skip"]) - set(cutouts)
    if missing:
        raise ValueError(f"Brak obrysu przedmiotu: {', '.join(sorted(missing))}")
    return cutouts


def correct_tone(cutout: Cutout, tone: dict) -> Cutout:
    """Przyciemnia ciemne i średnie tony wycinka, bo zdjęcia z miarką są jaśniejsze niż zdjęcia z drona."""
    levels = 255 * np.minimum(1, tone["gain"] * (np.arange(256) / 255) ** tone["power"])
    return Cutout(np.rint(levels).astype(np.uint8)[cutout.image], cutout.mask)


def take_example(image, box, cfg: dict, rng):
    """Okno z losowym przesunięciem oraz zmianą jasności, kontrastu i szumu."""
    height, width = image.shape[:2]
    options, ratio = cfg["classify"], width / FULL_WIDTH
    shift = rng.uniform(-1, 1, 2) * options["shift"]
    margin = math.ceil(max(options["window"] * ratio, box[2] - box[0], box[3] - box[1]) + options["shift"] * ratio) + 2
    left, top = max(0, math.floor(box[0]) - margin), max(0, math.floor(box[1]) - margin)
    region = image[top:math.ceil(box[3]) + margin, left:math.ceil(box[2]) + margin]
    changes = draw_changes(rng, [], *region.shape[1::-1], {**cfg["augment"], "rotate": 0, "zoom": 0, "blur": 0})
    region, _ = apply_changes(region, [], changes, rng)
    return window(region, (box[0] - left, box[1] - top, box[2] - left, box[3] - top), cfg, shift, width)


def pasted_example(cutout, photos: dict, scene: str, variant: str, cfg: dict, rng) -> tuple:
    """Przedmiot wklejony na zdjęcie pasa. Zbyt mały na zdjęciu ze strumienia trafia na wersję 4K tej sceny."""
    settings, options = cfg["augment"]["scenes"][scene], cfg["augment"]
    angle = rng.uniform(0, 360)
    for used in dict.fromkeys((variant, "4k")):
        photo = photos[scene, used]
        height, width = photo.image.shape[:2]
        ratio = width / FULL_WIDTH
        patch = render_cutout(cutout, settings["scale"] * ratio / options["ruler_scale"], angle, settings["blur"] * ratio)
        size = (patch.box[2] - patch.box[0], patch.box[3] - patch.box[1]) if patch.box else (0, 0)
        if max(size) >= cfg["classify"]["min_size"]:
            break
    else:
        raise ValueError("przedmiot jest mniejszy niż classify.min_size")
    shadow = [value * ratio for value in settings["shadow"]] if settings["shadow"] else None
    x, y = find_place(rng, size, photo.boxes, (height, width), Changes(), shadow, options["edge"] * ratio,
                      cfg["classify"]["window"] * ratio)
    image, box = paste(photo.image, patch, x, y, shadow, 1, options["shadow_opacity"])
    return take_example(image, box, cfg, rng), used


def draw_examples(cfg: dict, cutouts: dict, photos: dict):
    """Kolejne obrazki z opisem: najpierw wklejki po równo na każdym tle, potem ramki z drona."""
    backgrounds = [(scene, variant) for scene in cfg["augment"]["scenes"] for variant in VARIANTS]
    for number, cutout in cutouts.items():
        cutout = correct_tone(cutout, cfg["classify"]["tone"])
        for index in range(cfg["classify"]["per_object"]):
            scene, variant = backgrounds[index % len(backgrounds)]
            try:
                picture, used = pasted_example(cutout, photos, scene, variant, cfg,
                                               random_generator(cfg, "typy", number, index))
            except ValueError as error:
                raise ValueError(f"{number} na zdjęciu {scene}_{variant}: {error}") from None
            yield picture, number, "wklejka", scene, used
    for photo in photos.values():
        for order, (box, number) in enumerate(zip(photo.boxes, photo.objects), 1):
            for index in range(cfg["classify"]["drone_copies"]):
                rng = random_generator(cfg, "typy_dron", f"{photo.scene}_{photo.variant}_{order}", index)
                picture = np.rot90(take_example(photo.image, box, cfg, rng), int(rng.integers(4)))
                yield picture[:, ::-1] if rng.integers(2) else picture, number, "dron", photo.scene, photo.variant


def examples_digest(folder: Path) -> str:
    """Suma SHA-256 obrazków i ich opisu."""
    digest = hashlib.sha256()
    for path in [*sorted(folder.glob("obrazki/*.png")), folder / "obrazki.csv"]:
        digest.update(f"{path.name}\n{hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    return digest.hexdigest()


def build_examples(cfg: dict) -> Path:
    """Tworzy obrazki od nowa. Poprzednie zastępuje dopiero po udanym utworzeniu wszystkich."""
    check_settings(cfg)
    check_options(cfg["augment"])
    check_paste_options(cfg["augment"])
    outside = set(cfg["augment"]["scenes"]) - {row["scena"] for row in load_scenes(cfg) if row["zbior"] == "train"}
    if outside:
        raise ValueError(f"Sceny spoza zbioru treningowego w augment.scenes: {', '.join(sorted(outside))}")
    cutouts, photos = all_cutouts(cfg), drone_photos(cfg)
    out = types_dir(cfg)
    draft = out.with_name(f"{out.name}_w_budowie")
    shutil.rmtree(draft, ignore_errors=True)
    try:
        (draft / "obrazki").mkdir(parents=True)
        rows, counts = [], dict.fromkeys(OBJECTS, 0)
        for picture, number, source, scene, variant in draw_examples(cfg, cutouts, photos):
            counts[number] += 1
            name = f"{number}_{counts[number]:04d}.png"
            cv2.imwrite(str(draft / "obrazki" / name), picture)
            rows.append({"plik": name, "przedmiot": number, "kategoria": type_of(cfg, number), "zrodlo": source,
                         "scena": scene, "wariant": variant})
        pd.DataFrame(rows).to_csv(draft / "obrazki.csv", index=False)
        (draft / "zestaw.sha256").write_text(examples_digest(draft) + "\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(draft, ignore_errors=True)
        raise
    if out.exists():
        shutil.rmtree(out)
    draft.rename(out)
    return out


def current_examples(cfg: dict) -> str:
    """Suma obrazków, pod warunkiem że nie zmieniły się po utworzeniu."""
    folder = types_dir(cfg)
    saved = folder / "zestaw.sha256"
    if not saved.is_file():
        raise FileNotFoundError(f"Brak obrazków w {folder}. Najpierw: python -m src.pipeline typy_dane")
    digest = saved.read_text(encoding="utf-8").strip()
    if not (folder / "obrazki.csv").is_file() or examples_digest(folder) != digest:
        raise ValueError("Obrazki typów zmieniły się po utworzeniu. Najpierw: python -m src.pipeline typy_dane")
    return digest


def approve_examples(cfg: dict) -> None:
    digest = current_examples(cfg)
    (types_dir(cfg) / "zatwierdzone.sha256").write_text(digest + "\n", encoding="utf-8")


def approved_examples(cfg: dict) -> str:
    digest, saved = current_examples(cfg), types_dir(cfg) / "zatwierdzone.sha256"
    if not saved.is_file() or saved.read_text(encoding="utf-8").strip() != digest:
        raise ValueError("Obrazki typów nie są zatwierdzone. Obejrzyj podgląd, potem: "
                         "python -m src.pipeline typy_zatwierdz")
    return digest


def model_names(cfg: dict) -> list[str]:
    """Jeden model na każdy przedmiot widoczny na zdjęciach z drona i model do demonstracji."""
    return [*sorted(objects_in_splits(cfg, ("train", "val", "test"))), DEMO]


def excluded_objects(cfg: dict, model: str) -> set[str]:
    """Przedmioty, których model nie może widzieć w nauce, razem z innymi zdjęciami tej samej rzeczy."""
    if model not in model_names(cfg):
        raise ValueError(f"Nieznany model typów: {model}. Dostępne: {', '.join(model_names(cfg))}")
    excluded = objects_in_splits(cfg, ("val",)) if model == DEMO else {model}
    return excluded.union(*(group for group in cfg["classify"]["same_object"] if excluded & set(group)))


def take_evenly(rows: pd.DataFrame, count: int) -> pd.DataFrame:
    """Pierwsze obrazki, na zmianę z każdego przedmiotu."""
    turns = rows.groupby("przedmiot").cumcount()
    return rows.assign(kolej=turns).sort_values(["kolej", "przedmiot"]).head(count).drop(columns="kolej")


def training_set(cfg: dict, model: str) -> pd.DataFrame:
    """Obrazki dla jednego modelu, po tyle samo na kategorię: najpierw z drona, potem wklejki."""
    excluded, count = excluded_objects(cfg, model), cfg["classify"]["per_type"]
    rows = pd.read_csv(types_dir(cfg) / "obrazki.csv")
    rows = rows[~rows["przedmiot"].isin(excluded)]
    if model != DEMO:
        scenes = {photo["scena"] for photo in scene_objects(cfg) if model in photo["przedmioty"]}
        rows = rows[~((rows["zrodlo"] == "wklejka") & rows["scena"].isin(scenes))]
    parts = []
    for name in cfg["classify"]["types"]:
        examples = rows[rows["kategoria"] == name]
        if examples.empty:
            raise ValueError(f"Model {model}: kategoria {name} nie ma żadnego przykładu")
        drone = take_evenly(examples[examples["zrodlo"] == "dron"], count)
        chosen = pd.concat([drone, take_evenly(examples[examples["zrodlo"] == "wklejka"], count - len(drone))])
        if len(chosen) < count:
            raise ValueError(f"Model {model}: kategoria {name} ma {len(chosen)} obrazków, a classify.per_type to {count}")
        parts.append(chosen)
    return pd.concat(parts, ignore_index=True)


def scene_objects(cfg: dict) -> list[dict]:
    """Przedmioty widoczne na każdym zdjęciu z drona."""
    review = pd.read_csv(ROOT / cfg["paths"]["labels"] / "przeglad.csv")
    numbers = review["przedmiot"].str.split().str[0]
    return [{"scena": row["scena"], "przedmioty": set(numbers[review["zdjecie"] == f"{row['scena']}_{row['wariant']}"])}
            for row in load_scenes(cfg)]


def write_training_set(cfg: dict, model: str, folder: Path) -> pd.DataFrame:
    """Kopiuje obrazki do katalogów z numerem kategorii.

    `val` to część obrazków z nauki. Pokazuje tylko, czy model się nauczył, a nie jak radzi sobie z nowymi.
    """
    rows = training_set(cfg, model)
    for number, name in enumerate(cfg["classify"]["types"]):
        for split, step in (("train", 1), ("val", VAL_STEP)):
            target = folder / split / str(number)
            target.mkdir(parents=True)
            for file in rows.loc[rows["kategoria"] == name, "plik"].iloc[::step]:
                shutil.copyfile(types_dir(cfg) / "obrazki" / file, target / file)
    return rows


def preview_examples(cfg: dict, count: int = 8, side: int = 128) -> list[Path]:
    """Zapisuje nowe wycinki i arkusz każdej kategorii: w wierszu wklejki, a za nimi zdjęcia z drona."""
    out, folder = ROOT / cfg["paths"]["results"] / "podglad_typow", types_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / "nowe_wycinki.png"]
    cv2.imwrite(str(paths[0]), cutouts_sheet(new_cutouts(cfg), cfg["augment"]["ruler_scale"], 3))
    table = pd.read_csv(folder / "obrazki.csv")
    for name in cfg["classify"]["types"]:
        lines = []
        for number, rows in table[table["kategoria"] == name].groupby("przedmiot"):
            label = np.full((side, 90, 3), 255, np.uint8)
            cv2.putText(label, number, (6, side // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            tiles = [label]
            for source in ("wklejka", "dron"):
                part = rows[rows["zrodlo"] == source]
                files = part["plik"].iloc[::1 if source == "wklejka" else max(1, len(part) // count)].head(count).tolist()
                for file in files + [None] * (count - len(files)):
                    tile = np.full((side, side, 3), 255, np.uint8)
                    if file:
                        tile = cv2.resize(read_image(folder / "obrazki" / file), (side, side), interpolation=cv2.INTER_NEAREST)
                    tiles.append(cv2.copyMakeBorder(tile, 0, 0, 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
                tiles.append(np.full((side, 16, 3), 255, np.uint8))
            lines.append(cv2.copyMakeBorder(cv2.hconcat(tiles), 0, 4, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        paths.append(out / f"{name.translate(ASCII)}.png")
        cv2.imwrite(str(paths[-1]), cv2.vconcat(lines))
    return paths
