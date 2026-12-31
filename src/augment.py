"""Własne warianty zdjęć treningowych: przekształcenia scen, wklejone przedmioty i podgląd.

Zestaw powstaje w `data/warianty/<zestaw>/` wyłącznie ze scen treningowych. Trening może z niego
skorzystać dopiero po zatwierdzeniu, a każda późniejsza zmiana plików unieważnia zgodę.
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

from src.config import ROOT
from src.data import load_scenes, objects_in_splits, read_label_text, read_yolo_labels

SETS = ("przeksztalcenia", "wklejki")
LIMITS = {"brightness": 0.9, "contrast": 0.9, "noise": 100, "blur": 10, "rotate": 45, "zoom": 1}
CROP_ATTEMPTS = 500
FULL_WIDTH = 3840
PLACE_ATTEMPTS = 1000
SUPERSAMPLE = 4
EDGE_ALPHA = 0.25


@dataclass
class Changes:
    brightness: float = 1.0
    contrast: float = 1.0
    blur: float = 0.0
    noise: float = 0.0
    angle: float = 0.0
    scale: float = 1.0
    matrix: np.ndarray | None = None


@dataclass
class Cutout:
    image: np.ndarray
    mask: np.ndarray


@dataclass
class Patch:
    color: np.ndarray
    alpha: np.ndarray
    box: tuple[int, int, int, int] | None


def transform_points(matrix, points) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    return points @ matrix[:, :2].T + matrix[:, 2]


def transform_box(matrix, box) -> tuple[float, float, float, float]:
    """Prostokąt opisany na przekształconych rogach ramki."""
    x1, y1, x2, y2 = box
    corners = transform_points(matrix, [(x1, y1), (x2, y1), (x1, y2), (x2, y2)])
    return (*corners.min(axis=0).tolist(), *corners.max(axis=0).tolist())


def draw_geometry(rng, boxes, width: int, height: int, options: dict) -> tuple[float, float, np.ndarray]:
    """Losuje obrót, przybliżenie i kadr bez pustych rogów, obejmujący wszystkie ramki."""
    for _ in range(CROP_ATTEMPTS):
        angle = rng.uniform(-options["rotate"], options["rotate"])
        cos, sin = math.cos(math.radians(angle)), abs(math.sin(math.radians(angle)))
        scale = (cos + max(width / height, height / width) * sin) * rng.uniform(1, 1 + options["zoom"])
        half_x = (width * cos + height * sin) / (2 * scale)
        half_y = (height * cos + width * sin) / (2 * scale)
        center = (rng.uniform(half_x, max(width - half_x, half_x)), rng.uniform(half_y, max(height - half_y, half_y)))
        matrix = cv2.getRotationMatrix2D(center, angle, scale)
        matrix[:, 2] += (width / 2 - center[0], height / 2 - center[1])
        moved = [transform_box(matrix, box) for box in boxes]
        if all(x1 >= 0 and y1 >= 0 and x2 <= width and y2 <= height for x1, y1, x2, y2 in moved):
            return angle, scale, matrix
    raise ValueError("Nie udało się wylosować kadru ze wszystkimi przedmiotami. Zmniejsz augment.zoom lub augment.rotate.")


def draw_changes(rng, boxes, width: int, height: int, options: dict) -> Changes:
    """Losuje siłę każdego przekształcenia od zera do wartości z konfiguracji."""
    changes = Changes(brightness=1 + rng.uniform(-1, 1) * options["brightness"],
                      contrast=1 + rng.uniform(-1, 1) * options["contrast"],
                      blur=rng.uniform(0, 1) * options["blur"],
                      noise=rng.uniform(0, 1) * options["noise"])
    if options["rotate"] or options["zoom"]:
        changes.angle, changes.scale, changes.matrix = draw_geometry(rng, boxes, width, height, options)
    return changes


def apply_changes(image, boxes, changes: Changes, rng) -> tuple:
    """Zwraca zmienione zdjęcie i przeliczone ramki."""
    height, width = image.shape[:2]
    if changes.matrix is not None:
        pixels = changes.matrix.copy()
        pixels[:, 2] += pixels[:, :2].sum(axis=1) / 2 - 0.5
        image = cv2.warpAffine(image, pixels, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        boxes = [transform_box(changes.matrix, box) for box in boxes]
    result = image.astype(np.float32)
    if changes.contrast != 1:
        mean = float(result.mean())
        result = (result - mean) * changes.contrast + mean
    result *= changes.brightness
    if changes.blur > 0:
        result = cv2.GaussianBlur(result, (0, 0), changes.blur)
    if changes.noise > 0:
        result += rng.normal(0, changes.noise, result.shape).astype(np.float32)
    return np.clip(np.rint(result), 0, 255).astype(np.uint8), boxes


def yolo_text(boxes, width: int, height: int) -> str:
    return "".join(f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                   f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}\n" for x1, y1, x2, y2 in boxes)


def parse_polygon(text: str, width: int, height: int) -> np.ndarray:
    try:
        points = np.array([[float(value) for value in point.split(",")] for point in text.split()])
    except ValueError:
        raise ValueError("punkty muszą być parami liczb x,y") from None
    if len(points) < 3:
        raise ValueError("obrys i otwór muszą mieć co najmniej 3 punkty")
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("punkty muszą być parami liczb x,y")
    if points.min() < 0 or points[:, 0].max() > width or points[:, 1].max() > height:
        raise ValueError("punkt leży poza zdjęciem")
    points = np.rint(points).astype(np.int32)
    if cv2.contourArea(points) <= 0:
        raise ValueError("obrys ma zerowe pole")
    return points


def read_cutouts(cfg: dict, path: Path, forbidden: set[str]) -> dict[str, Cutout]:
    """Wycina przedmioty ze zdjęć z miarką według ręcznych obrysów z podanego pliku."""
    if not path.is_file():
        raise FileNotFoundError(f"Brak pliku z obrysami {path}")
    cutouts: dict[str, Cutout] = {}
    for line, row in enumerate(pd.read_csv(path, dtype=str, keep_default_na=False).itertuples(), 2):
        if row.przedmiot in forbidden:
            raise ValueError(f"{path}, linia {line}: przedmiot {row.przedmiot} jest niedozwolony")
        if row.przedmiot in cutouts:
            raise ValueError(f"{path}, linia {line}: przedmiot {row.przedmiot} się powtarza")
        source = ROOT / cfg["paths"]["source_materials"] / row.plik
        if not source.is_file():
            raise FileNotFoundError(f"Brak zdjęcia {source}")
        image = read_image(source)
        height, width = image.shape[:2]
        mask = np.zeros((height, width), np.uint8)
        try:
            polygon = parse_polygon(row.obrys, width, height)
            holes = [parse_polygon(text, width, height) for text in row.otwory.split(";") if text.strip()]
        except ValueError as error:
            raise ValueError(f"{path}, linia {line}: {error}") from None
        cv2.fillPoly(mask, [polygon], 1)
        for hole in holes:
            cv2.fillPoly(mask, [hole], 0)
        x, y, w, h = cv2.boundingRect(polygon)
        cutouts[row.przedmiot] = Cutout(image[y:y + h, x:x + w].copy(), mask[y:y + h, x:x + w].copy())
    if not cutouts:
        raise ValueError(f"Plik {path} nie zawiera przedmiotów")
    return cutouts


def load_cutouts(cfg: dict) -> dict[str, Cutout]:
    """Przedmioty do wariantów zdjęć treningowych, z obrysów w `wycinki.csv`.

    Odmawia użycia przedmiotów z listy zakazanych oraz widocznych na scenach walidacyjnych i testowych.
    """
    path = ROOT / cfg["paths"]["labels"] / "wycinki.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Brak pliku z obrysami {path}")
    return read_cutouts(cfg, path, set(cfg["augment"]["forbidden"]) | objects_in_splits(cfg, ("val", "test")))


def render_cutout(cutout: Cutout, scale: float, angle: float, blur: float) -> Patch:
    """Zmniejsza przedmiot do skali sceny i obraca. Ramka obejmuje sam przedmiot."""
    alpha = cutout.mask.astype(np.float32)
    color = cutout.image.astype(np.float32) * alpha[..., None]
    height, width = alpha.shape
    size = (max(1, round(width * scale * SUPERSAMPLE)), max(1, round(height * scale * SUPERSAMPLE)))
    color, alpha = (cv2.resize(layer, size, interpolation=cv2.INTER_AREA) for layer in (color, alpha))
    side = math.ceil(math.hypot(*size) / SUPERSAMPLE) + 2 * math.ceil(3 * blur) + 4
    matrix = cv2.getRotationMatrix2D(((size[0] - 1) / 2, (size[1] - 1) / 2), angle, 1)
    matrix[:, 2] += ((side * SUPERSAMPLE - size[0]) / 2, (side * SUPERSAMPLE - size[1]) / 2)
    layers = []
    for layer in (color, alpha):
        layer = cv2.warpAffine(layer, matrix, (side * SUPERSAMPLE, side * SUPERSAMPLE))
        layer = cv2.resize(layer, (side, side), interpolation=cv2.INTER_AREA)
        layers.append(cv2.GaussianBlur(layer, (0, 0), blur) if blur > 0 else layer)
    ys, xs = np.nonzero(layers[1] >= EDGE_ALPHA)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else None
    return Patch(*layers, box)


def paste(image, patch: Patch, x: int, y: int, shadow, gain: float, opacity: float) -> tuple:
    """Wkleja przedmiot tak, by jego ramka zaczynała się w punkcie (x, y). Cień nie wpływa na ramkę."""
    margin = 2 + (math.ceil(max(map(abs, shadow))) if shadow else 0)
    alpha = cv2.copyMakeBorder(patch.alpha, margin, margin, margin, margin, cv2.BORDER_CONSTANT)[..., None]
    color = cv2.copyMakeBorder(patch.color, margin, margin, margin, margin, cv2.BORDER_CONSTANT)
    side, height, width = alpha.shape[0], *image.shape[:2]
    left, top = x - patch.box[0] - margin, y - patch.box[1] - margin
    x1, y1, x2, y2 = max(left, 0), max(top, 0), min(left + side, width), min(top + side, height)
    inside = np.s_[y1 - top:y2 - top, x1 - left:x2 - left]
    result = image.copy()
    region = result[y1:y2, x1:x2].astype(np.float32)
    if shadow:
        shade = cv2.warpAffine(alpha[..., 0], np.float32([[1, 0, shadow[0]], [0, 1, shadow[1]]]), (side, side))
        region *= 1 - opacity * cv2.GaussianBlur(shade, (3, 3), 0)[..., None][inside]
    region = region * (1 - alpha[inside]) + np.minimum(color[inside] * gain, 255 * alpha[inside])
    result[y1:y2, x1:x2] = np.clip(np.rint(region), 0, 255).astype(np.uint8)
    return result, (x, y, x + patch.box[2] - patch.box[0], y + patch.box[3] - patch.box[1])


def find_place(rng, size, boxes, shape, changes: Changes, shadow, edge: float, gap: float) -> tuple[int, int]:
    """Losuje wolne miejsce widoczne w wybranym kadrze, z dala od krawędzi i innych przedmiotów."""
    height, width = shape
    dx, dy = shadow or (0, 0)
    low_x, high_x = math.ceil(edge), math.floor(width - edge - size[0])
    low_y, high_y = math.ceil(edge), math.floor(height - edge - size[1])
    if low_x <= high_x and low_y <= high_y:
        for _ in range(PLACE_ATTEMPTS):
            x, y = int(rng.integers(low_x, high_x + 1)), int(rng.integers(low_y, high_y + 1))
            area = (x + min(dx, 0) - gap, y + min(dy, 0) - gap, x + size[0] + max(dx, 0) + gap, y + size[1] + max(dy, 0) + gap)
            if any(area[0] < b[2] and b[0] < area[2] and area[1] < b[3] and b[1] < area[3] for b in boxes):
                continue
            seen = area if changes.matrix is None else transform_box(changes.matrix, area)
            if seen[0] >= 0 and seen[1] >= 0 and seen[2] <= width and seen[3] <= height:
                return x, y
    raise ValueError("Brak wolnego miejsca na wklejkę. Zmniejsz augment.pastes, augment.edge lub augment.zoom.")


def add_objects(rng, image, boxes, changes: Changes, cutouts: dict[str, Cutout], used: dict[str, int],
                scene: dict, options: dict) -> tuple:
    """Wkleja najrzadziej używane przedmioty. Zbyt małe w tej skali zastępuje kolejnymi."""
    height, width = image.shape[:2]
    ratio = width / FULL_WIDTH
    shadow = [value * ratio for value in scene["shadow"]] if scene["shadow"] else None
    order = sorted(rng.permutation(sorted(cutouts)).tolist(), key=used.get)
    boxes, pasted, skipped = list(boxes), [], []
    for number in order:
        if len(pasted) == options["pastes"]:
            break
        patch = render_cutout(cutouts[number], scene["scale"] * ratio / options["ruler_scale"], rng.uniform(0, 360),
                              scene["blur"] * ratio)
        size = (patch.box[2] - patch.box[0], patch.box[3] - patch.box[1]) if patch.box else (0, 0)
        if max(size) < options["min_size"]:
            skipped.append(number)
            continue
        x, y = find_place(rng, size, boxes, (height, width), changes, shadow, options["edge"] * ratio, options["gap"] * ratio)
        image, box = paste(image, patch, x, y, shadow, options["gain"], options["shadow_opacity"])
        boxes.append(box)
        pasted.append(number)
        used[number] += 1
    if len(pasted) < options["pastes"]:
        raise ValueError("Za mało przedmiotów spełnia augment.min_size na zdjęciu tej wielkości")
    return image, boxes, pasted, skipped


def variants_dir(cfg: dict, name: str) -> Path:
    if name not in SETS:
        raise ValueError(f"Nieznany zestaw wariantów: {name}. Dostępne: {', '.join(SETS)}")
    return ROOT / cfg["paths"]["variants"] / name


def check_options(options: dict) -> None:
    if type(options["variants"]) is not int or options["variants"] < 1:
        raise ValueError("augment.variants musi być liczbą całkowitą, co najmniej 1")
    for key, limit in LIMITS.items():
        value = options[key]
        if type(value) not in (int, float) or not 0 <= value <= limit:
            raise ValueError(f"augment.{key} musi być liczbą od 0 do {limit}")


def check_paste_options(options: dict) -> None:
    if type(options["pastes"]) is not int or options["pastes"] < 1:
        raise ValueError("augment.pastes musi być liczbą całkowitą, co najmniej 1")
    positive = {key: options[key] for key in ("ruler_scale", "gain", "min_size")}
    positive.update({f"scenes.{name}.scale": scene["scale"] for name, scene in options["scenes"].items()})
    for key, value in positive.items():
        if type(value) not in (int, float) or not 0 < value < math.inf:
            raise ValueError(f"augment.{key} musi być liczbą dodatnią")
    for key, limit in (("shadow_opacity", 1), ("gap", math.inf)):
        if type(options[key]) not in (int, float) or not 0 <= options[key] <= limit:
            raise ValueError(f"augment.{key} musi być liczbą od 0" + (f" do {limit}" if limit == 1 else ""))


def training_examples(cfg: dict) -> list[tuple[str, str, Path, Path]]:
    """Scena, nazwa, zdjęcie i etykieta z `data/dataset/`, tylko ze zbioru treningowego."""
    rows = [row for row in load_scenes(cfg) if row["zbior"] == "train"]
    allowed, configured = {row["scena"] for row in rows}, set(cfg["augment"]["scenes"])
    if configured - allowed:
        raise ValueError(f"Sceny spoza zbioru treningowego w augment.scenes: {', '.join(sorted(configured - allowed))}")
    if allowed - configured:
        raise ValueError(f"Brak skali w augment.scenes dla scen: {', '.join(sorted(allowed - configured))}")
    dataset, examples = ROOT / cfg["paths"]["dataset"], []
    for row in rows:
        name = f"{row['scena']}_{row['wariant']}"
        image, label = dataset / "images/train" / f"{name}.jpg", dataset / "labels/train" / f"{name}.txt"
        if not image.is_file():
            raise FileNotFoundError(f"Brak zdjęcia {image}. Najpierw: python -m src.pipeline zbior")
        if read_label_text(label) != read_label_text(ROOT / cfg["paths"]["labels"] / f"{name}.txt"):
            raise ValueError(f"Etykieta {name} w {dataset} jest nieaktualna. Najpierw: python -m src.pipeline zbior")
        examples.append((row["scena"], name, image, label))
    return examples


def read_image(path: Path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Nie można odczytać zdjęcia {path}")
    return image


def random_generator(cfg: dict, purpose: str, name: str, number: int):
    """Generator zależny od przeznaczenia, więc wklejki nie zmieniają losowania przekształceń."""
    digest = hashlib.sha256(f"{cfg['seed']}|{purpose}|{name}|{number}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def set_digest(folder: Path) -> str:
    """Suma SHA-256 zdjęć, etykiet i opisu zestawu."""
    digest = hashlib.sha256()
    for path in [*sorted(folder.glob("images/*.jpg")), *sorted(folder.glob("labels/*.txt")), folder / "warianty.csv"]:
        digest.update(f"{path.name}\n{hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    return digest.hexdigest()


def build_set(cfg: dict, name: str) -> Path:
    """Tworzy zestaw od nowa. Poprzedni zastępuje dopiero po udanym utworzeniu wszystkich wariantów."""
    out, options = variants_dir(cfg, name), cfg["augment"]
    check_options(options)
    examples = training_examples(cfg)
    cutouts = {}
    if name == "wklejki":
        check_paste_options(options)
        cutouts = load_cutouts(cfg)
    used = dict.fromkeys(cutouts, 0)
    draft = out.with_name(f"{name}_w_budowie")
    shutil.rmtree(draft, ignore_errors=True)
    try:
        (draft / "images").mkdir(parents=True)
        (draft / "labels").mkdir()
        rows = []
        for scene, source, image_path, label_path in examples:
            image = read_image(image_path)
            height, width = image.shape[:2]
            boxes = read_yolo_labels(label_path, width, height)
            for number in range(1, options["variants"] + 1):
                rng = random_generator(cfg, "przeksztalcenia", source, number)
                changes = draw_changes(rng, boxes, width, height, options)
                picture, objects, pasted, skipped = image, boxes, [], []
                if cutouts:
                    picture, objects, pasted, skipped = add_objects(
                        random_generator(cfg, "wklejki", source, number), image, boxes, changes, cutouts, used,
                        options["scenes"][scene], options)
                changed, moved = apply_changes(picture, objects, changes, rng)
                variant = f"{source}_w{number}"
                cv2.imwrite(str(draft / "images" / f"{variant}.jpg"), changed, [cv2.IMWRITE_JPEG_QUALITY, 95])
                (draft / "labels" / f"{variant}.txt").write_text(yolo_text(moved, width, height), encoding="utf-8")
                rows.append({"wariant": variant, "zrodlo": source, "obrot": round(changes.angle, 3),
                             "powiekszenie": round(changes.scale, 3), "jasnosc": round(changes.brightness, 3),
                             "kontrast": round(changes.contrast, 3), "rozmycie": round(changes.blur, 3),
                             "szum": round(changes.noise, 3), "wklejone": " ".join(pasted),
                             "pominiete": " ".join(skipped)})
        pd.DataFrame(rows).to_csv(draft / "warianty.csv", index=False)
        (draft / "zestaw.sha256").write_text(set_digest(draft) + "\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(draft, ignore_errors=True)
        raise
    if out.exists():
        shutil.rmtree(out)
    draft.rename(out)
    return out


def current_digest(cfg: dict, name: str) -> str:
    """Suma zestawu, pod warunkiem że jego pliki nie zmieniły się po utworzeniu."""
    folder = variants_dir(cfg, name)
    saved = folder / "zestaw.sha256"
    if not saved.is_file():
        raise FileNotFoundError(f"Brak zestawu {folder}. Najpierw: python -m src.pipeline warianty --zestaw {name}")
    digest = saved.read_text(encoding="utf-8").strip()
    if not (folder / "warianty.csv").is_file() or set_digest(folder) != digest:
        raise ValueError(f"Pliki zestawu {name} zmieniły się po utworzeniu. "
                         f"Najpierw: python -m src.pipeline warianty --zestaw {name}")
    return digest


def approve_set(cfg: dict, name: str) -> None:
    digest = current_digest(cfg, name)
    (variants_dir(cfg, name) / "zatwierdzone.sha256").write_text(digest + "\n", encoding="utf-8")


def approved_digest(cfg: dict, name: str) -> str:
    digest, saved = current_digest(cfg, name), variants_dir(cfg, name) / "zatwierdzone.sha256"
    if not saved.is_file() or saved.read_text(encoding="utf-8").strip() != digest:
        raise ValueError(f"Zestaw {name} nie jest zatwierdzony. Obejrzyj podgląd, potem: "
                         f"python -m src.pipeline zatwierdz --zestaw {name}")
    return digest


def preview_column(image, boxes, lines: list[str], width: int = 480, crop: int = 60):
    """Miniatura całego zdjęcia z ramkami, a pod nią powiększone przedmioty."""
    red, scale = (0, 0, 255), width / image.shape[1]
    thumb = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(thumb, (int(x1 * scale) - 4, int(y1 * scale) - 4), (int(x2 * scale) + 4, int(y2 * scale) + 4), red, 1)
    header = np.full((20 * len(lines) + 8, width, 3), 255, np.uint8)
    for number, line in enumerate(lines):
        cv2.putText(header, line, (6, 18 + 20 * number), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    zoom, side = 4, width // 2
    padded = cv2.copyMakeBorder(image, crop, crop, crop, crop, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    tiles = []
    for x1, y1, x2, y2 in boxes:
        left, top = round((x1 + x2) / 2) + crop - side // zoom // 2, round((y1 + y2) / 2) + crop - side // zoom // 2
        tile = cv2.resize(padded[top:top + side // zoom, left:left + side // zoom], (side, side),
                          interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(tile, (round((x1 + crop - left) * zoom) - 1, round((y1 + crop - top) * zoom) - 1),
                      (round((x2 + crop - left) * zoom), round((y2 + crop - top) * zoom)), red, 1)
        tiles.append(tile)
    if len(tiles) % 2:
        tiles.append(np.full((side, side, 3), 255, np.uint8))
    return cv2.vconcat([header, thumb, *(cv2.hconcat(tiles[i:i + 2]) for i in range(0, len(tiles), 2))])


def cutouts_sheet(cutouts: dict[str, Cutout], ruler_scale: float, columns: int = 5):
    """Wycinki na jaskrawym tle, z długością według linijki."""
    side, tiles = 360, []
    for number, cutout in cutouts.items():
        height, width = cutout.mask.shape
        length = max(cv2.minAreaRect(cv2.findNonZero(cutout.mask))[1]) / ruler_scale
        picture = np.where(cutout.mask[..., None] == 1, cutout.image, np.uint8([255, 0, 255]))
        scale = min((side - 20) / width, (side - 50) / height)
        picture = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        tile = np.full((side, side, 3), 255, np.uint8)
        tile[40:40 + picture.shape[0], 10:10 + picture.shape[1]] = picture
        cv2.putText(tile, f"{number}  {length:.1f} cm", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(tile)
    while len(tiles) % columns:
        tiles.append(np.full((side, side, 3), 255, np.uint8))
    return cv2.vconcat([cv2.hconcat(tiles[i:i + columns]) for i in range(0, len(tiles), columns)])


def preview_cutouts(cfg: dict) -> Path:
    """Zapisuje podgląd wszystkich wycinków."""
    cutouts = load_cutouts(cfg)
    check_paste_options(cfg["augment"])
    path = ROOT / cfg["paths"]["results"] / "podglad_wariantow" / "wycinki.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cutouts_sheet(cutouts, cfg["augment"]["ruler_scale"]))
    return path


def preview_set(cfg: dict, name: str) -> list[Path]:
    """Zapisuje jeden obraz na zdjęcie źródłowe: oryginał i wszystkie jego warianty."""
    folder = variants_dir(cfg, name)
    table = pd.read_csv(folder / "warianty.csv", keep_default_na=False)
    out = ROOT / cfg["paths"]["results"] / "podglad_wariantow"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob(f"{name}_*.png"):
        old.unlink()
    paths = []
    for _, source, image_path, label_path in training_examples(cfg):
        items = [(image_path, label_path, [source, "oryginal", "", *([""] if name == "wklejki" else [])])]
        for row in table[table["zrodlo"] == source].itertuples():
            items.append((folder / "images" / f"{row.wariant}.jpg", folder / "labels" / f"{row.wariant}.txt",
                          [row.wariant, f"jasnosc {row.jasnosc:.2f}  kontrast {row.kontrast:.2f}  szum {row.szum:.1f}",
                           f"obrot {row.obrot:.1f}  powiekszenie {row.powiekszenie:.2f}  rozmycie {row.rozmycie:.2f}",
                           *([f"wklejone: {row.wklejone}"] if row.wklejone else [])]))
        columns = []
        for image_file, label_file, lines in items:
            image = read_image(image_file)
            columns.append(preview_column(image, read_yolo_labels(label_file, image.shape[1], image.shape[0]), lines))
        height = max(column.shape[0] for column in columns)
        paths.append(out / f"{name}_{source}.png")
        cv2.imwrite(str(paths[-1]), cv2.hconcat([
            cv2.copyMakeBorder(c, 0, height - c.shape[0], 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            for c in columns]))
    return paths
