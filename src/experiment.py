"""Eksperyment: wpływ progu pewności na liczbę poprawnych i błędnych wykryć.

Zapisuje wyniki w jednym, wspólnym formacie, żeby dało się porównać YOLO z innymi
metodami na tym samym podziale testowym.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd

from src.config import ROOT
from src.data import read_yolo_labels
from src.detect import detect_image, detect_tiled
from src.evaluate import localization_metrics


def sweep_confidence(model, test_images: list[Path], thresholds: list[float], cfg: dict,
                     baseline=None) -> pd.DataFrame:
    """Dla każdego zdjęcia testowego i każdego progu: TP/FP/FN, IoU, precision, recall, F1.

    `model` to model douczony (detekcja kafelkami). `baseline` to opcjonalnie model bez douczania
    (detekcja na całym zdjęciu), oceniany przy najniższym progu jako punkt odniesienia.
    """
    labels_dir = ROOT / cfg["paths"]["dataset"] / "labels" / "test"
    iou_thr = cfg["detect"]["iou_threshold"]
    rows = []
    for path in test_images:
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        gt = read_yolo_labels(labels_dir / f"{path.stem}.txt", width, height)
        # jedna detekcja przy najniższym progu, wyższe progi to filtr tych samych wykryć
        detections = detect_tiled(model, image, path.name, min(thresholds), cfg)
        for thr in thresholds:
            boxes = [d.box for d in detections if d.confidence >= thr]
            rows.append({"zdjecie": path.name, "model": "douczony", "prog": thr, "wykryc": len(boxes),
                         **localization_metrics(boxes, gt, iou_thr)})
        if baseline is not None:
            boxes = [d.box for d in detect_image(baseline, str(path), min(thresholds), cfg["detect"]["imgsz"])]
            rows.append({"zdjecie": path.name, "model": "bazowy", "prog": min(thresholds), "wykryc": len(boxes),
                         **localization_metrics(boxes, gt, iou_thr)})
    return pd.DataFrame(rows)


def plot_precision_recall(results_table, out_path: str) -> None:
    """TODO: krzywa precision/recall (i próg pewności) do sprawozdania."""
    raise NotImplementedError("TODO: wykres")
