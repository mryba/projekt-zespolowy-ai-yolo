"""Dane: indeks zdjęć, metadane, podział train/val/test, zbiór YOLO i kafelki.

Jednostką podziału jest obiekt/scena (FOD_xx), nie pojedyncze zdjęcie. To samo
zdjęcie ujęte dwa razy nie może trafić do różnych zbiorów (przeciek danych).

Przebieg dla zdjęć z drona:
1. `data/labels/sceny.csv` mówi, który plik z materiałów należy do której sceny i zbioru.
2. `build_dataset` kopiuje te zdjęcia do `data/dataset/` w układzie YOLO
   (images/ i labels/ z podziałem na train, val, test) razem z etykietami z `data/labels/`.
3. `make_tiles` tnie zdjęcia na kafelki w pełnej rozdzielczości i przelicza ramki,
   bo obiekty mają kilka-kilkadziesiąt pikseli i po zmniejszeniu całego zdjęcia znikają.
"""
from __future__ import annotations

import csv
import random
import re
import shutil
from pathlib import Path

import cv2

from src.config import ROOT

SPLITS = ("train", "val", "test")

# FOD_01_GT_20260824_114626.jpg  /  FOD_01_DSC02171.JPG
FILENAME_RE = re.compile(r"^(?P<object_id>FOD_\d+)_(?P<rest>.+)\.(jpg|jpeg)$", re.IGNORECASE)


def parse_filename(name: str) -> dict | None:
    """Wyciąga id obiektu (FOD_xx) z nazwy pliku. None, gdy nazwa nie pasuje."""
    m = FILENAME_RE.match(name)
    if not m:
        return None
    return {"object_id": m.group("object_id"), "file": name}


def build_index(images_dir: str | Path):
    """TODO: zwróć tabelę (pandas) zdjęć: plik, object_id, typ (GT / z miarką), rozmiar."""
    raise NotImplementedError("TODO: indeks zdjęć")


def split_by_object(index, ratios: dict, seed: int):
    """TODO: podział train/val/test po object_id (bez przecieku między zbiorami).

    Dla zdjęć z drona podział jest już ustalony ręcznie w `data/labels/sceny.csv`.
    Ta funkcja przyda się, gdy dojdą kolejne zdjęcia (np. od prowadzącego).
    """
    raise NotImplementedError("TODO: podział po obiekcie")


def load_scenes(cfg: dict) -> list[dict]:
    """Wczytuje opis scen: scena, karta, wariant (4k/stream), plik w materiałach, zbiór."""
    with open(ROOT / cfg["paths"]["scenes"], encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_data_yaml(dataset_dir: Path, class_names: list[str]) -> Path:
    """Zapisuje data.yaml dla Ultralytics.

    Ścieżka bezwzględna jest liczona na bieżącym komputerze, dlatego plik generujemy,
    a nie trzymamy w gicie.
    """
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(class_names))
    path = dataset_dir / "data.yaml"
    path.write_text(f"path: {dataset_dir.resolve()}\ntrain: images/train\nval: images/val\n"
                    f"test: images/test\nnames:\n{names}\n", encoding="utf-8")
    return path


def build_dataset(cfg: dict) -> Path:
    """Buduje zbiór YOLO w `data/dataset/` z materiałów prowadzącego i etykiet z `data/labels/`.

    Nazwa każdego zdjęcia to `{scena}_{wariant}.jpg` (np. S3_4k.jpg); etykieta ma tę samą nazwę z `.txt`.
    """
    src_dir = ROOT / cfg["paths"]["source_materials"]
    labels_dir = ROOT / cfg["paths"]["labels"]
    out = ROOT / cfg["paths"]["dataset"]
    if out.exists():
        shutil.rmtree(out)                      # budujemy od zera, żeby nie zostały stare pliki
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
    for row in load_scenes(cfg):
        name = f"{row['scena']}_{row['wariant']}"
        image = src_dir / row["plik"]
        if not image.is_file():
            raise FileNotFoundError(f"Brak zdjęcia {image}. Skopiuj materiały do {src_dir}.")
        shutil.copy2(image, out / "images" / row["zbior"] / f"{name}.jpg")
        shutil.copy2(labels_dir / f"{name}.txt", out / "labels" / row["zbior"] / f"{name}.txt")
    write_data_yaml(out, cfg["detect"]["class_names"])
    return out


def tile_starts(length: int, size: int, step: int) -> list[int]:
    """Początki kafelków wzdłuż jednego boku; ostatni kafelek dosunięty do krawędzi."""
    last = max(length - size, 0)
    starts = list(range(0, last + 1, step))
    if starts[-1] != last:
        starts.append(last)
    return starts


def read_yolo_labels(path: Path, width: int, height: int) -> list[tuple[float, float, float, float]]:
    """Etykieta YOLO (ułamki 0-1: środek i rozmiar) -> ramki w pikselach (x1, y1, x2, y2)."""
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            _, cx, cy, w, h = map(float, line.split())
            boxes.append(((cx - w / 2) * width, (cy - h / 2) * height,
                          (cx + w / 2) * width, (cy + h / 2) * height))
    return boxes


def make_tiles(cfg: dict) -> Path:
    """Tnie zdjęcia z `data/dataset/` na kafelki i zapisuje zbiór YOLO w `data/dataset_kafelki/`.

    Trening: wszystkie kafelki z obiektem plus losowe kafelki z samym tłem (przykłady negatywne).
    Walidacja i test: wszystkie kafelki, żeby ocena obejmowała całe zdjęcie.
    """
    t = cfg["tiles"]
    size, step = t["size"], t["step"]
    src = ROOT / cfg["paths"]["dataset"]
    out = ROOT / cfg["paths"]["tiles"]
    rng = random.Random(cfg["seed"])
    if out.exists():
        shutil.rmtree(out)
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        positive, negative = [], []
        for image_path in sorted((src / "images" / split).glob("*.jpg")):
            image = cv2.imread(str(image_path))
            height, width = image.shape[:2]
            boxes = read_yolo_labels(src / "labels" / split / f"{image_path.stem}.txt", width, height)
            for y0 in tile_starts(height, size, step):
                for x0 in tile_starts(width, size, step):
                    tile = image[y0:y0 + size, x0:x0 + size]
                    th, tw = tile.shape[:2]
                    lines = []
                    for x1, y1, x2, y2 in boxes:
                        # część ramki widoczna w kafelku
                        a1, b1, a2, b2 = max(x1, x0), max(y1, y0), min(x2, x0 + tw), min(y2, y0 + th)
                        if a2 <= a1 or b2 <= b1:
                            continue
                        if (a2 - a1) * (b2 - b1) < t["min_visible"] * (x2 - x1) * (y2 - y1):
                            continue
                        lines.append(f"0 {((a1 + a2) / 2 - x0) / tw:.6f} {((b1 + b2) / 2 - y0) / th:.6f} "
                                     f"{(a2 - a1) / tw:.6f} {(b2 - b1) / th:.6f}")
                    (positive if lines else negative).append((f"{image_path.stem}_x{x0}_y{y0}", tile, lines))
        if split == "train":
            negative = rng.sample(negative, min(len(negative), t["negatives_per_positive"] * len(positive)))
        for name, tile, lines in positive + negative:
            cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), tile, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                                encoding="utf-8")
        print(f"{split}: kafelki z obiektem {len(positive)}, z samym tłem {len(negative)}")
    write_data_yaml(out, cfg["detect"]["class_names"])
    return out
