"""Od etykiet do wybranego progu i końcowej oceny, krok po kroku.

Uruchomienie z katalogu głównego repozytorium (po aktywacji .venv):

    python -m src.pipeline podglad    # materiały + data/labels -> results/podglad_etykiet
    python -m src.pipeline zbior      # materiały + data/labels -> data/dataset
    python -m src.pipeline kafelki    # data/dataset -> data/dataset_kafelki
    python -m src.pipeline trening    # douczanie YOLO -> runs/<nazwa>/weights/best.pt
    python -m src.pipeline prog       # walidacja: tabela progów i wybrany próg
    python -m src.pipeline ocena      # test: jedna, końcowa ocena z wybranym progiem
    python -m src.pipeline wszystko   # zbior, kafelki, trening i prog po kolei

Własne warianty zdjęć treningowych (zestaw: przeksztalcenia albo wklejki):

    python -m src.pipeline wycinki                              # podgląd przedmiotów do wklejania
    python -m src.pipeline warianty --zestaw przeksztalcenia    # data/dataset -> data/warianty i podgląd
    python -m src.pipeline zatwierdz --zestaw przeksztalcenia   # po obejrzeniu podglądu
    python -m src.pipeline kafelki --zestaw przeksztalcenia     # tak samo trening i prog
    python -m src.pipeline porownanie                           # walidacja: bez wariantów i z nimi
    python -m src.pipeline ocena --zestaw <wybrany>             # test: raz, tylko dla wybranego zestawu

Parametry (rozmiar kafelka, liczba epok, urządzenie, progi) są w config.yaml.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import pandas as pd

from src.augment import SETS, approve_set, approved_digest, build_set, preview_cutouts, preview_set, variants_dir
from src.config import ROOT, load_config
from src.data import (build_dataset, data_digest as join_digests, labels_digest, load_scenes, make_tiles,
                      objects_in_splits, preview_labels)
from src.detect import load_model, train, training_schedule, weights_path
from src.evaluate import scores
from src.experiment import compare_runs, final_evaluation, select_threshold, sweep_confidence

CHANGES = ["wariant", "zrodlo", "obrot", "powiekszenie", "jasnosc", "kontrast", "rozmycie", "szum"]


def use_set(cfg: dict, name: str) -> dict:
    """Konfiguracja przebiegu z wybranym zestawem wariantów. Dla `brak` bez zmian."""
    if name == "brak":
        return cfg
    base, cfg = cfg, copy.deepcopy(cfg)
    cfg["zestaw"], cfg["odniesienie"] = name, base
    cfg["train"]["name"] = f"{cfg['augment']['run_prefix']}_{name}"
    cfg["paths"]["tiles"] = f"{cfg['paths']['tiles']}_{name}"
    return cfg


def required_set(cfg: dict) -> str:
    if "zestaw" not in cfg:
        raise ValueError(f"Podaj zestaw wariantów: --zestaw {' albo '.join(SETS)}")
    return cfg["zestaw"]


def data_digest(cfg: dict) -> str:
    """Suma bieżących danych treningowych: etykiety i, jeśli jest wybrany, zatwierdzony zestaw wariantów."""
    return join_digests(labels_digest(cfg), approved_digest(cfg, cfg["zestaw"]) if "zestaw" in cfg else None)


def steps_per_epoch(cfg: dict) -> int:
    tiles = ROOT / cfg["paths"]["tiles"] / "images/train"
    count = len(list(tiles.glob("*.jpg")))
    if not count:
        raise FileNotFoundError(f"Brak kafelków treningowych w {tiles}. Najpierw: python -m src.pipeline kafelki")
    return math.ceil(count / cfg["train"]["batch"])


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
    if not saved.is_file() or saved.read_text(encoding="utf-8").strip() != data_digest(cfg):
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
    if "zestaw" in cfg:
        digest = approved_digest(cfg, cfg["zestaw"])
        out = make_tiles(cfg, variants_dir(cfg, cfg["zestaw"]), digest)
    else:
        out = make_tiles(cfg)
    print("Kafelki zapisane:", out.relative_to(ROOT))


def run_cutouts(cfg: dict) -> None:
    print("Podgląd zapisany:", preview_cutouts(cfg).relative_to(ROOT))


def run_variants(cfg: dict) -> None:
    name = required_set(cfg)
    ensure_open(cfg)
    out = build_set(cfg, name)
    print("Warianty zapisane:", out.relative_to(ROOT))
    for path in preview_set(cfg, name):
        print("Podgląd zapisany:", path.relative_to(ROOT))


def run_approval(cfg: dict) -> None:
    name = required_set(cfg)
    ensure_open(cfg)
    approve_set(cfg, name)
    print("Zatwierdzony zestaw:", name)


def run_training(cfg: dict) -> None:
    ensure_open(cfg)
    tiles = ROOT / cfg["paths"]["tiles"]
    digest, used = data_digest(cfg), tiles / "etykiety.sha256"
    if not used.is_file() or used.read_text(encoding="utf-8").strip() != digest:
        raise ValueError("Brak kafelków z bieżących etykiet, zbuduj zbiór i kafelki od nowa: "
                         "python -m src.pipeline zbior, potem kafelki")
    saved = weights_path(cfg).parent / "etykiety.sha256"
    saved.unlink(missing_ok=True)
    schedule = training_schedule(steps_per_epoch(cfg), cfg) if "zestaw" in cfg else None
    if schedule:
        print("Ustawienia przeliczone na równą liczbę kroków:", schedule)
    best = train(load_model(cfg["detect"]["model"]), tiles / "data.yaml", cfg, schedule)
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


def test_scores(cfg: dict) -> dict:
    """Wynik końcowy modelu douczonego, osobno dla wersji 4K i ze strumienia. Pusty przed oceną."""
    path, result = results_dir(cfg) / "ocena_koncowa.csv", {}
    if path.is_file():
        table = pd.read_csv(path)
        table = table[table["model"] == "douczony"]
        for variant in ("4k", "stream"):
            rows = table[table["zdjecie"].str.endswith(f"_{variant}.jpg")]
            tp, fp, fn = (int(rows[key].sum()) for key in ("TP", "FP", "FN"))
            result.update({f"test_{variant}_{key}": value
                           for key, value in {"TP": tp, "FP": fp, "FN": fn, **scores(tp, fp, fn)}.items()})
    return result


def describe_run(cfg: dict, name: str) -> dict:
    """Dane treningowe, długość nauki i wynik walidacji jednego przebiegu."""
    out, weights, steps = results_dir(cfg), trained_weights(cfg), steps_per_epoch(cfg)
    if not (out / "prog_walidacja.csv").is_file():
        raise FileNotFoundError(f"Brak {out / 'prog_walidacja.csv'}. Najpierw: python -m src.pipeline prog")
    table = pd.read_csv(out / "prog_walidacja.csv")
    threshold, path = select_threshold(table), out / "prog.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    if (saved["prog"] if saved else None) != threshold:
        raise ValueError(f"Próg w {path} nie zgadza się z tabelą progów. Najpierw: python -m src.pipeline prog")
    if saved and saved["model_sha256"] != file_digest(weights):
        raise ValueError(f"Próg przebiegu {cfg['train']['name']} wybrano dla innych wag. "
                         "Najpierw: python -m src.pipeline prog")
    row = table[table["prog"] == (table["prog"].max() if threshold is None else threshold)].iloc[0]
    training = [scene for scene in load_scenes(cfg) if scene["zbior"] == "train"]
    images, objects, epochs = len(training), objects_in_splits(cfg, ("train",)), cfg["train"]["epochs"]
    if name != "brak":
        variants = pd.read_csv(variants_dir(cfg, name) / "warianty.csv", keep_default_na=False)
        images += len(variants)
        objects = objects.union(*variants["wklejone"].astype(str).str.split())
        epochs = training_schedule(steps, cfg)["epochs"]
    done = len(pd.read_csv(weights.parents[1] / "results.csv"))
    return {"zestaw": name, "przebieg": cfg["train"]["name"], "zdjec": images,
            "scen": len({scene["scena"] for scene in training}), "przedmiotow": len(objects),
            "kafelkow": len(list((ROOT / cfg["paths"]["tiles"] / "images/train").glob("*.jpg"))),
            "epoki_plan": epochs, "krokow_plan": epochs * steps, "krokow_wykonane": done * steps, "prog": threshold,
            **{f"val_{key}": int(row[key]) for key in ("TP", "FP", "FN")}, **test_scores(cfg)}


def build_comparison(base: dict) -> pd.DataFrame:
    """Porównanie wszystkich przebiegów. Wybór zestawu zależy tylko od walidacji."""
    names = ["brak", SETS[0], *(name for name in SETS[1:] if variants_dir(base, name).exists())]
    rows = [describe_run(use_set(base, name), name) for name in names]
    changes = [pd.read_csv(variants_dir(base, name) / "warianty.csv")[CHANGES] for name in names[1:]]
    if any(not changes[0].equals(other) for other in changes[1:]):
        raise ValueError("Zestawy mają różne przekształcenia, więc różnią się nie tylko wklejkami. Utwórz je od nowa "
                         "z tymi samymi ustawieniami.")
    table = compare_runs(rows)
    finished = [row["zestaw"] for row in rows[1:] if (results_dir(use_set(base, row["zestaw"])) / "ocena_koncowa.csv").exists()]
    if finished and table.loc[table["wybrany"], "zestaw"].tolist() != finished:
        raise ValueError(f"Ocena końcowa dotyczy zestawu {', '.join(finished)}, a walidacja wskazuje teraz inny. "
                         "Nowe porównanie wymaga innego augment.run_prefix.")
    return table


def run_comparison(cfg: dict) -> None:
    if "zestaw" in cfg:
        raise ValueError("Krok porownanie obejmuje wszystkie przebiegi, uruchom go bez opcji --zestaw")
    table = build_comparison(cfg)
    path = ROOT / cfg["paths"]["results"] / "porownanie_wariantow.csv"
    table.to_csv(path, index=False)
    print(table.T.to_string(header=False))
    chosen = table.loc[table["wybrany"], "zestaw"].tolist()
    print(f"Wybrany zestaw: {chosen[0]}" if chosen else "Żaden zestaw z wariantami nie trafił w obiekt walidacyjny.")
    print("Porównanie zapisane:", path.relative_to(ROOT))


def ensure_selected(cfg: dict) -> None:
    """Test wolno ocenić raz i tylko dla zestawu wybranego na walidacji."""
    name, base = cfg["zestaw"], cfg["odniesienie"]
    path = ROOT / cfg["paths"]["results"] / "porownanie_wariantow.csv"
    for other in SETS:
        result = results_dir(use_set(base, other)) / "ocena_koncowa.csv"
        if other != name and result.exists():
            raise FileExistsError(f"Inny zestaw ma już wynik końcowy: {result}")
    if not path.is_file():
        raise FileNotFoundError(f"Brak {path}. Najpierw: python -m src.pipeline porownanie")
    table = pd.read_csv(path)
    if table.loc[table["wybrany"], "zestaw"].tolist() != [name]:
        raise ValueError(f"Zestaw {name} nie jest wybrany w {path}")
    current = build_comparison(base)
    if current.loc[current["wybrany"], "zestaw"].tolist() != [name]:
        raise ValueError(f"Porównanie w {path} jest nieaktualne, wybrany byłby inny zestaw. "
                         "Najpierw: python -m src.pipeline porownanie")


def run_final(cfg: dict) -> None:
    ensure_open(cfg)
    if "zestaw" in cfg:
        ensure_selected(cfg)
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
         "prog": run_threshold, "ocena": run_final, "warianty": run_variants, "zatwierdz": run_approval,
         "porownanie": run_comparison, "wycinki": run_cutouts}


def main() -> None:
    parser = argparse.ArgumentParser(description="Trening i ocena YOLO na kafelkach.")
    parser.add_argument("krok", choices=[*STEPS, "wszystko"])
    parser.add_argument("--zestaw", choices=["brak", *SETS], default="brak")
    args = parser.parse_args()
    if args.krok == "wszystko" and args.zestaw != "brak":
        sys.exit("Błąd: krok wszystko nie obsługuje zestawów, bo warianty trzeba najpierw obejrzeć i zatwierdzić.")
    cfg = use_set(load_config(), args.zestaw)
    for name in (ALL_STEPS if args.krok == "wszystko" else [args.krok]):
        print(f"--- {name}")
        try:
            STEPS[name](cfg)
        except (FileNotFoundError, FileExistsError, ValueError) as error:
            sys.exit(f"Błąd: {error}")


if __name__ == "__main__":
    main()
