"""Poziom 1 (priorytet): wykrycie anomalii, czyli obcego obiektu na pasie.

Wynik dla zdjęcia: lista detekcji (ramka, pewność). Położenie = identyfikator zdjęcia i ramka
w pikselach. Przeliczenie na metry i pozycja na pasie są poza zakresem (różna wysokość lotu,
brak metadanych w plikach).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torchvision

from src.config import ROOT
from src.data import tile_starts

CLOSE_MOSAIC = 10
WARMUP_EPOCHS = 3.0


@dataclass
class Detection:
    image: str
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float

    @property
    def box(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


def load_model(model_name: str | Path):
    """Ładuje model YOLO (Ultralytics). `yolo11n.pt` pobiera się przy pierwszym użyciu."""
    from ultralytics import YOLO        # import tutaj, bo biblioteka ładuje się kilka-kilkanaście sekund
    return YOLO(str(model_name))


def weights_path(cfg: dict) -> Path:
    """Ścieżka do najlepszych wag z treningu opisanego w config.yaml."""
    return ROOT / cfg["paths"]["runs"] / cfg["train"]["name"] / "weights" / "best.pt"


def training_schedule(steps_per_epoch: int, cfg: dict) -> dict:
    """Epoki dające tyle samo kroków nauki co przebieg odniesienia, niezależnie od wielkości zbioru.

    Cierpliwość, rozgrzewka i końcówka bez mozaiki zajmują tę samą część treningu co w odniesieniu.
    """
    t = cfg["train"]
    epochs = max(1, math.floor(cfg["augment"]["steps"] / steps_per_epoch + 0.5))
    ratio = epochs / t["epochs"]
    return {"epochs": epochs, "patience": max(1, math.floor(t["patience"] * ratio + 0.5)),
            "close_mosaic": math.floor(CLOSE_MOSAIC * ratio + 0.5), "warmup_epochs": WARMUP_EPOCHS * ratio}


def train(model, data_yaml: str | Path, cfg: dict, schedule: dict | None = None) -> Path:
    """Douczanie na jednej klasie „obiekt_obcy” (transfer learning). Zwraca ścieżkę do best.pt."""
    t = cfg["train"]
    schedule = schedule or {"epochs": t["epochs"], "patience": t["patience"]}
    model.train(data=str(data_yaml), imgsz=t["imgsz"], batch=t["batch"],
                device=t["device"], seed=cfg["seed"], workers=0, **schedule,
                project=str(ROOT / cfg["paths"]["runs"]), name=t["name"], exist_ok=True, plots=True)
    return weights_path(cfg)


def detect_image(model, image_path: str, conf: float, imgsz: int) -> list[Detection]:
    """Inferencja na całym zdjęciu (zdjęcie zmniejszane do `imgsz`)."""
    result = model.predict(image_path, imgsz=imgsz, conf=conf, verbose=False)[0]
    return [Detection(Path(image_path).name, *b, c)
            for b, c in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist())]


def detect_tiled(model, image, image_name: str, conf: float, cfg: dict) -> list[Detection]:
    """Inferencja kafelkami w pełnej rozdzielczości, tak jak przy treningu.

    Wykrycia z kafelków przesuwamy do układu całego zdjęcia, a powtórzenia z zachodzących
    na siebie kafelków usuwamy przez NMS (zostaje ramka o najwyższej pewności).
    """
    size, step = cfg["tiles"]["size"], cfg["tiles"]["step"]
    height, width = image.shape[:2]
    boxes, scores = [], []
    for y0 in tile_starts(height, size, step):
        for x0 in tile_starts(width, size, step):
            result = model.predict(image[y0:y0 + size, x0:x0 + size], imgsz=size, conf=conf,
                                   device=cfg["train"]["device"], verbose=False)[0]
            for b, c in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()):
                boxes.append([b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0])
                scores.append(c)
    if not boxes:
        return []
    keep = torchvision.ops.nms(torch.tensor(boxes), torch.tensor(scores),
                               cfg["experiment"]["nms_iou"]).tolist()
    return [Detection(image_name, *boxes[i], scores[i]) for i in keep]


def save_detections(detections: list[Detection], csv_path: str, images_dir: str) -> None:
    """TODO: zapis do CSV oraz obrazów z narysowanymi ramkami."""
    raise NotImplementedError("TODO: zapis wyników")
