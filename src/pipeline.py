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

Typ wykrytego obiektu (5 szerokich kategorii albo „do rozpoznania"):

    python -m src.pipeline typy_dane        # wklejki i ramki z drona -> data/typy i podgląd
    python -m src.pipeline typy_zatwierdz   # po obejrzeniu podglądu
    python -m src.pipeline typy_trening     # po jednym modelu na oceniany przedmiot -> runs/typy_<model>
    python -m src.pipeline typy_ocena       # raz: 9 przedmiotów, każdy nieznany swojemu modelowi
    python -m src.pipeline typy_demo        # wykrycia na S2 z typem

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

import cv2
import pandas as pd

from src.augment import (SETS, approve_set, approved_digest, build_set, preview_cutouts, preview_set, read_image,
                         variants_dir)
from src.classify import (UNRECOGNIZED, classify_object, evaluate_types, model_dir, model_info, summarize_types,
                          train_type_model)
from src.config import ROOT, load_config
from src.data import (build_dataset, data_digest as join_digests, labels_digest, load_scenes, make_tiles,
                      objects_in_splits, preview_labels)
from src.detect import detect_tiled, load_model, train, training_schedule, weights_path
from src.evaluate import scores
from src.experiment import compare_runs, final_evaluation, select_threshold, sweep_confidence
from src.report import Alert, Status
from src.type_data import (ASCII, DEMO, approve_examples, approved_examples, build_examples, check_settings,
                           excluded_objects, model_names, preview_examples)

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


def chosen_threshold(cfg: dict, weights: Path) -> float:
    """Próg wybrany na walidacji dla tych samych wag."""
    path = results_dir(cfg) / "prog.json"
    if not path.is_file():
        raise FileNotFoundError(f"Brak wybranego progu {path}. Najpierw: python -m src.pipeline prog")
    chosen = json.loads(path.read_text(encoding="utf-8"))
    if chosen["model_sha256"] != file_digest(weights):
        raise ValueError("Próg wybrano dla innych wag. Najpierw: python -m src.pipeline prog")
    return chosen["prog"]


def run_final(cfg: dict) -> None:
    ensure_open(cfg)
    if "zestaw" in cfg:
        ensure_selected(cfg)
    weights = trained_weights(cfg)
    threshold = chosen_threshold(cfg, weights)
    images = split_images(cfg, "test")
    models = {"douczony": load_model(weights), "bazowy": load_model(cfg["detect"]["model"])}
    table = final_evaluation(models, images, threshold, cfg)
    path = results_dir(cfg) / "ocena_koncowa.csv"
    with open(path, "x", encoding="utf-8", newline="") as file:
        table.to_csv(file, index=False)
    print(table.to_string(index=False))
    print("Wynik końcowy zapisany:", path.relative_to(ROOT))


def types_results(cfg: dict) -> Path:
    return ROOT / cfg["paths"]["results"] / cfg["classify"]["run_prefix"]


def refuse_set(cfg: dict) -> None:
    if "zestaw" in cfg:
        raise ValueError("Kroki typów uruchom bez opcji --zestaw")


def ensure_types_open(cfg: dict) -> None:
    """Dane, nauka i ocena typów są zamknięte z chwilą zapisania oceny."""
    refuse_set(cfg)
    path = types_results(cfg) / "ocena_typow.csv"
    if path.exists():
        raise FileExistsError(f"Ocena typów już istnieje: {path}. Nowa ocena wymaga innego classify.run_prefix "
                              "w config.yaml.")


def run_type_data(cfg: dict) -> None:
    ensure_types_open(cfg)
    print("Obrazki zapisane:", build_examples(cfg).relative_to(ROOT))
    for path in preview_examples(cfg):
        print("Podgląd zapisany:", path.relative_to(ROOT))


def run_type_approval(cfg: dict) -> None:
    ensure_types_open(cfg)
    approve_examples(cfg)
    print("Zatwierdzone obrazki typów")


def run_type_training(cfg: dict) -> None:
    ensure_types_open(cfg)
    check_settings(cfg)
    digest, fits = approved_examples(cfg), {}
    for name in model_names(cfg):
        info = model_info(cfg, name, digest)
        print(f"Model {name}:", "gotowy, pomijam" if info else "nauka")
        fits[name] = (info or train_type_model(cfg, name, digest))["trafnosc_nauki"]
    print("Trafność na obrazkach z nauki (nie jest to wynik na nowych przedmiotach):")
    for name, fit in fits.items():
        print(f"  {name}: {fit:.0%}" + ("  niedouczony" if fit < cfg["classify"]["min_fit"] else ""))


def ready_model(cfg: dict, name: str, digest: str) -> None:
    """Zatrzymuje pracę, gdy modelu nie ma, jest nieaktualny, niedouczony albo widział wyłączony przedmiot."""
    info = model_info(cfg, name, digest)
    if info is None:
        raise ValueError(f"Brak modelu typów {name} dla bieżących danych i ustawień. "
                         "Najpierw: python -m src.pipeline typy_trening")
    if info["trafnosc_nauki"] < cfg["classify"]["min_fit"]:
        raise ValueError(f"Model typów {name} jest niedouczony: {info['trafnosc_nauki']:.0%} na obrazkach z nauki")
    seen = set(pd.read_csv(model_dir(cfg, name) / "obrazki.csv")["przedmiot"]) & excluded_objects(cfg, name)
    if seen:
        raise ValueError(f"Model typów {name} widział w nauce wyłączony przedmiot: {', '.join(sorted(seen))}")


def run_type_evaluation(cfg: dict) -> None:
    ensure_types_open(cfg)
    check_settings(cfg)
    digest = approved_examples(cfg)
    for name in model_names(cfg):
        ready_model(cfg, name, digest)
    table = evaluate_types(cfg)
    summary, out = summarize_types(cfg, table), types_results(cfg)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "podsumowanie.csv", index=False)
    with open(out / "ocena_typow.csv", "x", encoding="utf-8", newline="") as file:
        table.to_csv(file, index=False)
    print(table.to_string(index=False))
    print(summary.to_string(index=False))
    print("Ocena typów zapisana:", (out / "ocena_typow.csv").relative_to(ROOT))


def draw_alerts(image, alerts: list[Alert]):
    """Ramki z podpisem: pewność wykrycia, a po niej typ, jeśli był sprawdzany."""
    picture, size = image.copy(), max(1, round(image.shape[1] / 1280))
    for alert in alerts:
        x1, y1, x2, y2 = (round(value) for value in alert.box)
        text = f"wykryty {alert.confidence:.2f}"
        if alert.status != Status.DETECTED:
            text += f", {alert.label or alert.status.value}"
        text = text.translate(ASCII)
        cv2.rectangle(picture, (x1 - 4 * size, y1 - 4 * size), (x2 + 4 * size, y2 + 4 * size), (0, 0, 255), size)
        cv2.putText(picture, text, (x1 - 4 * size, max(12 * size, y1 - 8 * size)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * size,
                    (0, 0, 255), size, cv2.LINE_AA)
    return picture


def run_type_demo(cfg: dict) -> None:
    """Wykrycia na scenie walidacyjnej S2 z typem. Typ nie zmienia wykryć."""
    refuse_set(cfg)
    check_settings(cfg)
    weights = trained_weights(cfg)
    threshold, enabled = chosen_threshold(cfg, weights), cfg["classify"]["enabled"]
    if enabled:
        ready_model(cfg, DEMO, approved_examples(cfg))
    images = split_images(cfg, "val")
    detector = load_model(weights)
    recognizer = load_model(model_dir(cfg, DEMO) / "weights/last.pt") if enabled else None
    out, preview = types_results(cfg), ROOT / cfg["paths"]["results"] / "podglad_typow"
    out.mkdir(parents=True, exist_ok=True)
    preview.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in images:
        image, alerts = read_image(path), []
        for found in detect_tiled(detector, image, path.name, threshold, cfg):
            alert, best, certainty = Alert(path.name, found.box, found.confidence), "", ""
            if enabled:
                answer = classify_object(recognizer, image, found.box, cfg)
                best, certainty = answer.najlepsza, round(answer.pewnosc, 4)
                known = answer.odpowiedz != UNRECOGNIZED
                alert.status = Status.RECOGNIZED if known else Status.UNRECOGNIZED
                alert.label = answer.odpowiedz if known else None
            alerts.append(alert)
            rows.append([alert.image, *(round(value, 1) for value in alert.box), round(alert.confidence, 4),
                         alert.status.value, alert.label or "", best, certainty])
        cv2.imwrite(str(preview / f"demo_{path.stem}.jpg"), draw_alerts(image, alerts))
    table = pd.DataFrame(rows, columns=["zdjecie", "x1", "y1", "x2", "y2", "pewnosc_wykrycia", "status", "typ", "najlepsza",
                                        "pewnosc_typu"])
    table.to_csv(out / "demo_S2.csv", index=False)
    print(table.to_string(index=False) if rows else "Brak wykryć na zdjęciach walidacyjnych.")
    print("Demonstracja zapisana:", (out / "demo_S2.csv").relative_to(ROOT))


ALL_STEPS = ("zbior", "kafelki", "trening", "prog")
STEPS = {"podglad": run_preview, "zbior": run_dataset, "kafelki": run_tiles, "trening": run_training,
         "prog": run_threshold, "ocena": run_final, "warianty": run_variants, "zatwierdz": run_approval,
         "porownanie": run_comparison, "wycinki": run_cutouts, "typy_dane": run_type_data,
         "typy_zatwierdz": run_type_approval, "typy_trening": run_type_training,
         "typy_ocena": run_type_evaluation, "typy_demo": run_type_demo}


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
