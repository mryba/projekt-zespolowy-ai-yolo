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
import hashlib
import math
import random
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

from src.config import ROOT

SPLITS = ("train", "val", "test")
LABEL_TOLERANCE = 1e-6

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


def read_label_text(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Brak etykiety {path}")
    return path.read_text(encoding="utf-8")


def files_digest(paths: list[Path]) -> str:
    """Suma SHA-256 nazw i treści plików, niezależna od kolejności na liście."""
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda p: p.name):
        digest.update(f"{path.name}\n{read_label_text(path)}\n".encode())
    return digest.hexdigest()


def labels_digest(cfg: dict) -> str:
    """Suma bieżących etykiet treningowych i walidacyjnych."""
    labels = ROOT / cfg["paths"]["labels"]
    return files_digest([labels / f"{row['scena']}_{row['wariant']}.txt"
                         for row in load_scenes(cfg) if row["zbior"] in ("train", "val")])


def data_digest(labels: str, variants: str | None) -> str:
    """Suma danych treningowych: same etykiety albo etykiety razem z zestawem wariantów."""
    return labels if variants is None else hashlib.sha256(f"{labels}\n{variants}".encode()).hexdigest()


def objects_in_splits(cfg: dict, splits: tuple[str, ...]) -> set[str]:
    """Numery przedmiotów przypisanych w `przeglad.csv` do scen z podanych zbiorów."""
    names = {f"{row['scena']}_{row['wariant']}" for row in load_scenes(cfg) if row["zbior"] in splits}
    with open(ROOT / cfg["paths"]["labels"] / "przeglad.csv", encoding="utf-8") as f:
        return {number for row in csv.DictReader(f) if row["zdjecie"] in names
                for number in re.findall(r"FOD-\d+", row["przedmiot"])}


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
    examples = []
    for row in load_scenes(cfg):
        name = f"{row['scena']}_{row['wariant']}"
        image, label = src_dir / row["plik"], labels_dir / f"{name}.txt"
        if not image.is_file():
            raise FileNotFoundError(f"Brak zdjęcia {image}. Skopiuj materiały do {src_dir}.")
        if not label.is_file():
            raise FileNotFoundError(f"Brak etykiety {label}")
        examples.append((name, row["zbior"], image, label))
    if out.exists():
        shutil.rmtree(out)                      # budujemy od zera, żeby nie zostały stare pliki
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
    for name, split, image, label in examples:
        shutil.copy2(image, out / "images" / split / f"{name}.jpg")
        shutil.copy2(label, out / "labels" / split / f"{name}.txt")
    write_data_yaml(out, cfg["detect"]["class_names"])
    return out


def tile_starts(length: int, size: int, step: int) -> list[int]:
    """Początki kafelków wzdłuż jednego boku; ostatni kafelek dosunięty do krawędzi."""
    last = max(length - size, 0)
    starts = list(range(0, last + 1, step))
    if starts[-1] != last:
        starts.append(last)
    return starts


def parse_yolo_line(line: str) -> tuple[float, float, float, float]:
    """Sprawdza linię etykiety i zwraca środek i rozmiar ramki jako ułamki 0-1."""
    fields = line.split()
    if len(fields) != 5:
        raise ValueError(f"oczekiwano 5 pól, jest {len(fields)}")
    if fields[0] != "0":
        raise ValueError(f"nieznana klasa {fields[0]}")
    try:
        cx, cy, w, h = map(float, fields[1:])
    except ValueError:
        raise ValueError("współrzędne muszą być liczbami") from None
    if not all(map(math.isfinite, (cx, cy, w, h))):
        raise ValueError("współrzędne muszą być skończone")
    if w <= 0 or h <= 0:
        raise ValueError("rozmiar ramki musi być dodatni")
    if min(cx - w / 2, cy - h / 2) < -LABEL_TOLERANCE or max(cx + w / 2, cy + h / 2) > 1 + LABEL_TOLERANCE:
        raise ValueError("ramka wychodzi poza zdjęcie")
    return cx, cy, w, h


def read_yolo_labels(path: Path, width: int, height: int) -> list[tuple[float, float, float, float]]:
    """Etykieta YOLO (ułamki 0-1: środek i rozmiar) -> ramki w pikselach (x1, y1, x2, y2)."""
    boxes = []
    for number, line in enumerate(read_label_text(path).splitlines(), 1):
        if line.strip():
            try:
                cx, cy, w, h = parse_yolo_line(line)
            except ValueError as error:
                raise ValueError(f"Błędna etykieta {path}, linia {number}: {error}") from None
            boxes.append(((cx - w / 2) * width, (cy - h / 2) * height,
                          (cx + w / 2) * width, (cy + h / 2) * height))
    return boxes


def preview_object(image, box: tuple[float, float, float, float], title: str, margin: int, zoom: int):
    """Powiększony wycinek bez ramki i z ramką; podziałka co 5 pikseli zdjęcia."""
    height, width = image.shape[:2]
    left, top = max(math.floor(box[0]) - margin, 0), max(math.floor(box[1]) - margin, 0)
    right, bottom = min(math.ceil(box[2]) + margin, width), min(math.ceil(box[3]) + margin, height)
    crop = cv2.resize(image[top:bottom, left:right], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    framed = crop.copy()
    corners = [round((value - start) * zoom) for value, start in zip(box, (left, top, left, top))]
    cv2.rectangle(framed, tuple(corners[:2]), tuple(corners[2:]), (0, 0, 255), 1)
    panels = []
    for picture in (crop, framed):
        panel = cv2.copyMakeBorder(picture, 40, 10, 50, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for x in range(math.ceil(left / 5) * 5, right, 5):
            position = 50 + (x - left) * zoom
            cv2.line(panel, (position, 34), (position, 40), (0, 0, 0), 1)
            if x % 10 == 0:
                cv2.putText(panel, str(x), (position - 12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
        for y in range(math.ceil(top / 5) * 5, bottom, 5):
            position = 40 + (y - top) * zoom
            cv2.line(panel, (44, position), (50, position), (0, 0, 0), 1)
            if y % 10 == 0:
                cv2.putText(panel, str(y), (8, position + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
        panels.append(panel)
    result = cv2.hconcat(panels)
    cv2.putText(result, title, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return result


def preview_labels(cfg: dict) -> list[Path]:
    """Zapisuje podgląd wszystkich ramek: jeden obraz na wariant zdjęcia."""
    materials, labels = ROOT / cfg["paths"]["source_materials"], ROOT / cfg["paths"]["labels"]
    margin, zoom = cfg["preview"]["margin"], cfg["preview"]["zoom"]
    variants: dict[str, list] = {}
    for row in load_scenes(cfg):
        name = f"{row['scena']}_{row['wariant']}"
        image_path, label_path = materials / row["plik"], labels / f"{name}.txt"
        for path in (image_path, label_path):
            if not path.is_file():
                raise FileNotFoundError(f"Brak pliku {path}")
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Nie można odczytać zdjęcia {image_path}")
        height, width = image.shape[:2]
        for number, box in enumerate(read_yolo_labels(label_path, width, height), 1):
            title = f"{name} #{number}  {box[2] - box[0]:.1f} x {box[3] - box[1]:.1f} px"
            variants.setdefault(row["wariant"], []).append(preview_object(image, box, title, margin, zoom))
    out = ROOT / cfg["paths"]["results"] / "podglad_etykiet"
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for variant, tiles in sorted(variants.items()):
        height, width = max(t.shape[0] for t in tiles), max(t.shape[1] for t in tiles)
        padded = [cv2.copyMakeBorder(t, 0, height - t.shape[0], 0, width - t.shape[1],
                                     cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
        if len(padded) % 2:
            padded.append(np.full_like(padded[0], 255))
        rows = [cv2.hconcat(padded[i:i + 2]) for i in range(0, len(padded), 2)]
        paths.append(out / f"{variant}.png")
        cv2.imwrite(str(paths[-1]), cv2.vconcat(rows))
    return paths


def make_tiles(cfg: dict, variants: Path | None = None, variants_digest: str | None = None) -> Path:
    """Tnie zdjęcia z `data/dataset/` na kafelki i zapisuje zbiór YOLO w `data/dataset_kafelki/`.

    Trening: wszystkie kafelki z obiektem plus losowe kafelki z samym tłem (przykłady negatywne).
    Walidacja i test: wszystkie kafelki, żeby ocena obejmowała całe zdjęcie.
    Własne warianty zdjęć (`variants`) trafiają tylko do treningu, obok oryginałów.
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
        images = [(path, src / "labels" / split) for path in sorted((src / "images" / split).glob("*.jpg"))]
        if split == "train" and variants is not None:
            images += [(path, variants / "labels") for path in sorted((variants / "images").glob("*.jpg"))]
        for image_path, labels_dir in images:
            image = cv2.imread(str(image_path))
            height, width = image.shape[:2]
            boxes = read_yolo_labels(labels_dir / f"{image_path.stem}.txt", width, height)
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
    used = [path for split in ("train", "val") for path in (src / "labels" / split).glob("*.txt")]
    (out / "etykiety.sha256").write_text(data_digest(files_digest(used), variants_digest) + "\n", encoding="utf-8")
    write_data_yaml(out, cfg["detect"]["class_names"])
    return out
