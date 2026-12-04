"""Trening próbny od etykiet do wyników, krok po kroku.

Uruchomienie z katalogu głównego repozytorium (po aktywacji .venv):

    python -m src.pipeline zbior      # materiały + data/labels -> data/dataset
    python -m src.pipeline kafelki    # data/dataset -> data/dataset_kafelki
    python -m src.pipeline trening    # douczanie YOLO -> runs/<nazwa>/weights/best.pt
    python -m src.pipeline ocena      # test: tabela progów, porównanie z modelem bazowym
    python -m src.pipeline wszystko   # wszystkie kroki po kolei

Parametry (rozmiar kafelka, liczba epok, urządzenie, progi) są w config.yaml.
"""
from __future__ import annotations

import argparse

from src.config import ROOT, load_config
from src.data import build_dataset, make_tiles
from src.detect import load_model, train, weights_path
from src.experiment import sweep_confidence


def run_dataset(cfg: dict) -> None:
    out = build_dataset(cfg)
    print("Zbiór zapisany:", out.relative_to(ROOT))


def run_tiles(cfg: dict) -> None:
    out = make_tiles(cfg)
    print("Kafelki zapisane:", out.relative_to(ROOT))


def run_training(cfg: dict) -> None:
    model = load_model(cfg["detect"]["model"])
    best = train(model, ROOT / cfg["paths"]["tiles"] / "data.yaml", cfg)
    print("Wagi:", best.relative_to(ROOT))


def run_evaluation(cfg: dict) -> None:
    weights = weights_path(cfg)
    if not weights.is_file():
        raise FileNotFoundError(f"Brak wag {weights}. Najpierw: python -m src.pipeline trening")
    test_images = sorted((ROOT / cfg["paths"]["dataset"] / "images" / "test").glob("*.jpg"))
    table = sweep_confidence(load_model(weights), test_images, cfg["experiment"]["conf_sweep"], cfg,
                             baseline=load_model(cfg["detect"]["model"]))
    out = ROOT / cfg["paths"]["results"] / cfg["train"]["name"]
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "ocena_test.csv", index=False)
    print(table.to_string(index=False))
    print("Tabela zapisana:", (out / "ocena_test.csv").relative_to(ROOT))


STEPS = {"zbior": run_dataset, "kafelki": run_tiles, "trening": run_training, "ocena": run_evaluation}


def main() -> None:
    parser = argparse.ArgumentParser(description="Trening próbny YOLO na kafelkach.")
    parser.add_argument("krok", choices=[*STEPS, "wszystko"])
    args = parser.parse_args()
    cfg = load_config()
    for name in (STEPS if args.krok == "wszystko" else [args.krok]):
        print(f"--- {name}")
        STEPS[name](cfg)


if __name__ == "__main__":
    main()
