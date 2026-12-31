"""Od etykiet do wybranego progu i końcowej oceny, krok po kroku.

Uruchomienie z katalogu głównego repozytorium (po aktywacji .venv):

    python -m src.pipeline podglad    # materiały + data/labels -> results/podglad_etykiet
    python -m src.pipeline zbior      # materiały + data/labels -> data/dataset
    python -m src.pipeline kafelki    # data/dataset -> data/dataset_kafelki
    python -m src.pipeline trening    # douczanie YOLO -> runs/<nazwa>/weights/best.pt
    python -m src.pipeline prog       # walidacja: tabela progów i wybrany próg
    python -m src.pipeline ocena      # test: jedna, końcowa ocena z wybranym progiem
    python -m src.pipeline wszystko   # zbior, kafelki, trening i prog po kolei

Parametry (rozmiar kafelka, liczba epok, urządzenie, progi) są w config.yaml.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from src.config import ROOT, load_config
from src.data import build_dataset, labels_digest, make_tiles, preview_labels
from src.detect import load_model, train, weights_path
from src.experiment import final_evaluation, select_threshold, sweep_confidence


def results_dir(cfg: dict) -> Path:
    return ROOT / cfg["paths"]["results"] / cfg["train"]["name"]


def ensure_open(cfg: dict) -> None:
    """Zatrzymuje pracę, gdy przebieg ma już wynik końcowy."""
    path = results_dir(cfg) / "ocena_koncowa.csv"
    if path.exists():
        raise FileExistsError(f"Wynik końcowy już istnieje: {path}. Nowy przebieg wymaga innej nazwy "
                              "train.name w config.yaml.")


def trained_weights(cfg: dict) -> Path:
    """Wagi z treningu na bieżących etykietach."""
    weights = weights_path(cfg)
    if not weights.is_file():
        raise FileNotFoundError(f"Brak wag {weights}. Najpierw: python -m src.pipeline trening")
    saved = weights.parent / "etykiety.sha256"
    if not saved.is_file() or saved.read_text(encoding="utf-8").strip() != labels_digest(cfg):
        raise ValueError("Wagi nie pochodzą z treningu na bieżących etykietach. "
                         "Najpierw: python -m src.pipeline wszystko")
    return weights


def split_images(cfg: dict, split: str) -> list[Path]:
    folder = ROOT / cfg["paths"]["dataset"] / "images" / split
    images = sorted(folder.glob("*.jpg"))
    if not images:
        raise FileNotFoundError(f"Brak zdjęć w {folder}. Najpierw: python -m src.pipeline zbior")
    return images


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_preview(cfg: dict) -> None:
    for path in preview_labels(cfg):
        print("Podgląd zapisany:", path.relative_to(ROOT))


def run_dataset(cfg: dict) -> None:
    out = build_dataset(cfg)
    print("Zbiór zapisany:", out.relative_to(ROOT))


def run_tiles(cfg: dict) -> None:
    out = make_tiles(cfg)
    print("Kafelki zapisane:", out.relative_to(ROOT))


def run_training(cfg: dict) -> None:
    ensure_open(cfg)
    tiles = ROOT / cfg["paths"]["tiles"]
    digest, used = labels_digest(cfg), tiles / "etykiety.sha256"
    if not used.is_file() or used.read_text(encoding="utf-8").strip() != digest:
        raise ValueError("Brak kafelków z bieżących etykiet, zbuduj zbiór i kafelki od nowa: "
                         "python -m src.pipeline zbior, potem kafelki")
    saved = weights_path(cfg).parent / "etykiety.sha256"
    saved.unlink(missing_ok=True)
    best = train(load_model(cfg["detect"]["model"]), tiles / "data.yaml", cfg)
    saved.write_text(digest + "\n", encoding="utf-8")
    print("Wagi:", best.relative_to(ROOT))


def run_threshold(cfg: dict) -> None:
    ensure_open(cfg)
    weights, images = trained_weights(cfg), split_images(cfg, "val")
    table = sweep_confidence(load_model(weights), images, cfg["experiment"]["conf_sweep"], cfg)
    out = results_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "prog_walidacja.csv", index=False)
    print(table.to_string(index=False))
    threshold, path = select_threshold(table), out / "prog.json"
    if threshold is None:
        path.unlink(missing_ok=True)
        print("Progu nie wybrano: model nie znalazł żadnego obiektu na walidacji.")
        return
    path.write_text(json.dumps({"prog": threshold, "model_sha256": file_digest(weights)}, indent=2) + "\n",
                    encoding="utf-8")
    print(f"Wybrany próg: {threshold}. Zapisany: {path.relative_to(ROOT)}")


def run_final(cfg: dict) -> None:
    ensure_open(cfg)
    weights = trained_weights(cfg)
    out = results_dir(cfg)
    if not (out / "prog.json").is_file():
        raise FileNotFoundError(f"Brak wybranego progu {out / 'prog.json'}. Najpierw: python -m src.pipeline prog")
    chosen = json.loads((out / "prog.json").read_text(encoding="utf-8"))
    if chosen["model_sha256"] != file_digest(weights):
        raise ValueError("Próg wybrano dla innych wag. Najpierw: python -m src.pipeline prog")
    images = split_images(cfg, "test")
    models = {"douczony": load_model(weights), "bazowy": load_model(cfg["detect"]["model"])}
    table = final_evaluation(models, images, chosen["prog"], cfg)
    path = out / "ocena_koncowa.csv"
    with open(path, "x", encoding="utf-8", newline="") as file:
        table.to_csv(file, index=False)
    print(table.to_string(index=False))
    print("Wynik końcowy zapisany:", path.relative_to(ROOT))


ALL_STEPS = ("zbior", "kafelki", "trening", "prog")
STEPS = {"podglad": run_preview, "zbior": run_dataset, "kafelki": run_tiles, "trening": run_training,
         "prog": run_threshold, "ocena": run_final}


def main() -> None:
    parser = argparse.ArgumentParser(description="Trening i ocena YOLO na kafelkach.")
    parser.add_argument("krok", choices=[*STEPS, "wszystko"])
    args = parser.parse_args()
    cfg = load_config()
    for name in (ALL_STEPS if args.krok == "wszystko" else [args.krok]):
        print(f"--- {name}")
        try:
            STEPS[name](cfg)
        except (FileNotFoundError, FileExistsError, ValueError) as error:
            sys.exit(f"Błąd: {error}")


if __name__ == "__main__":
    main()
