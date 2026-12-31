"""Eksperyment: wpływ progu pewności na liczbę poprawnych i błędnych wykryć.

Próg wybieramy na zbiorze walidacyjnym. Zbiór testowy służy do jednej, końcowej oceny.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd

from src.config import ROOT
from src.data import read_yolo_labels
from src.detect import detect_tiled
from src.evaluate import localization_metrics, scores


def load_example(path: Path, cfg: dict) -> tuple:
    """Zdjęcie i ramki z jego etykiety."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Nie można odczytać zdjęcia {path}")
    height, width = image.shape[:2]
    return image, read_yolo_labels(ROOT / cfg["paths"]["labels"] / f"{path.stem}.txt", width, height)


def sweep_confidence(model, images: list[Path], thresholds: list[float], cfg: dict) -> pd.DataFrame:
    """TP, FP i FN zsumowane ze wszystkich zdjęć oraz miary, po jednym wierszu na próg."""
    totals = {threshold: [0, 0, 0] for threshold in thresholds}
    objects: dict[str, int] = {}
    for path in images:
        image, truth = load_example(path, cfg)
        scene = path.stem.rsplit("_", 1)[0]
        objects[scene] = max(objects.get(scene, 0), len(truth))
        detections = detect_tiled(model, image, path.name, min(thresholds), cfg)
        for threshold in thresholds:
            boxes = [d.box for d in detections if d.confidence >= threshold]
            result = localization_metrics(boxes, truth, cfg["detect"]["iou_threshold"])
            for index, key in enumerate(("TP", "FP", "FN")):
                totals[threshold][index] += result[key]
    return pd.DataFrame([{"prog": threshold, "TP": tp, "FP": fp, "FN": fn, **scores(tp, fp, fn),
                          "scen": len(objects), "obiektow": sum(objects.values())}
                         for threshold, (tp, fp, fn) in totals.items()])


def select_threshold(table: pd.DataFrame) -> float | None:
    """Najwyższy recall, potem precision, potem wyższy próg. None, gdy nie ma żadnego trafienia."""
    hits = table[table["TP"] > 0]
    if hits.empty:
        return None
    ranking = [(row.TP / (row.TP + row.FN), row.TP / (row.TP + row.FP), row.prog) for row in hits.itertuples()]
    return float(max(ranking)[2])


def compare_runs(rows: list[dict]) -> pd.DataFrame:
    """Tabela przebiegów z zaznaczonym zestawem wariantów wybranym na walidacji.

    Kolejność: recall, precision, a przy remisie wcześniejszy, czyli prostszy zestaw. Przebieg `brak`
    jest tylko punktem odniesienia. Zestaw bez progu nie może zostać wybrany.
    """
    table, ranking = [], []
    for index, row in enumerate(rows):
        tp, fp, fn = row["val_TP"], row["val_FP"], row["val_FN"]
        table.append({**row, **{f"val_{key}": value for key, value in scores(tp, fp, fn).items()}, "wybrany": False})
        if row["zestaw"] != "brak" and row["prog"] is not None and tp:
            ranking.append((tp / (tp + fn), tp / (tp + fp), -index))
    if ranking:
        table[-max(ranking)[2]]["wybrany"] = True
    return pd.DataFrame(table)


def final_evaluation(models: dict, images: list[Path], threshold: float, cfg: dict) -> pd.DataFrame:
    """Ocena każdego modelu na tych samych zdjęciach, z jednym progiem i tym samym sposobem wykrywania."""
    rows = []
    for path in images:
        image, truth = load_example(path, cfg)
        for name, model in models.items():
            boxes = [d.box for d in detect_tiled(model, image, path.name, threshold, cfg)]
            rows.append({"zdjecie": path.name, "model": name, "prog": threshold, "wykryc": len(boxes),
                         **localization_metrics(boxes, truth, cfg["detect"]["iou_threshold"]),
                         "scen": 1, "obiektow": len(truth)})
    return pd.DataFrame(rows)


def plot_precision_recall(results_table, out_path: str) -> None:
    """TODO: krzywa precision/recall (i próg pewności) do sprawozdania."""
    raise NotImplementedError("TODO: wykres")
