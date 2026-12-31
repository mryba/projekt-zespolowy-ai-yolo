"""Poziom 2 (mały eksperyment): typ wykrytego obiektu, czyli jedna z 5 szerokich kategorii.

Uruchamiane tylko dla obiektów wykrytych na poziomie 1 i nie zmienia wykryć. Wynik to kategoria
albo „do rozpoznania", gdy model nie jest dość pewny. Nie jest to rozpoznawanie 22 przedmiotów.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import ROOT
from src.detect import load_model
from src.type_data import VARIANTS, drone_photos, type_of, window, write_training_set

UNRECOGNIZED = "do rozpoznania"
NO_ADVANTAGE_UP_TO = 3
BETTER_FROM = 5


@dataclass
class Answer:
    odpowiedz: str
    najlepsza: str
    pewnosc: float


def choose(confidences: dict[str, float], threshold: float) -> Answer:
    """Kategoria o najwyższej pewności, jeśli jest jedna i osiąga próg."""
    if not confidences:
        raise ValueError("Model nie podał pewności dla żadnej kategorii")
    top = max(confidences.values())
    best = [name for name, value in confidences.items() if value == top]
    return Answer(best[0] if len(best) == 1 and top >= threshold else UNRECOGNIZED, ", ".join(best), top)


def classify_object(model, image, box: tuple[float, float, float, float], cfg: dict) -> Answer:
    """Typ przedmiotu w ramce podanej w pikselach zdjęcia."""
    options = cfg["classify"]
    result = model.predict(window(image, box, cfg), imgsz=options["imgsz"], device="cpu", verbose=False)[0]
    names = list(options["types"])
    return choose({names[int(result.names[index])]: value for index, value in enumerate(result.probs.data.tolist())},
                  options["threshold"])


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settings_digest(cfg: dict) -> str:
    """Suma ustawień rozpoznawania i ziarna losowości, bez samego włącznika."""
    settings = {key: value for key, value in cfg["classify"].items() if key != "enabled"}
    return hashlib.sha256(json.dumps([settings, cfg["seed"]], ensure_ascii=False).encode()).hexdigest()


def model_dir(cfg: dict, name: str) -> Path:
    return ROOT / cfg["paths"]["runs"] / f"{cfg['classify']['run_prefix']}_{name}"


def model_info(cfg: dict, name: str, digest: str) -> dict | None:
    """Opis modelu nauczonego na tych samych danych i ustawieniach. None, gdy takiego nie ma."""
    folder = model_dir(cfg, name)
    path, weights = folder / "model.json", folder / "weights/last.pt"
    if not path.is_file() or not weights.is_file():
        return None
    info = json.loads(path.read_text(encoding="utf-8"))
    current = {"dane_sha256": digest, "ustawienia_sha256": settings_digest(cfg), "model_sha256": file_digest(weights)}
    return info if all(info.get(key) == value for key, value in current.items()) else None


def save_model_info(cfg: dict, name: str, digest: str, fit: float) -> dict:
    folder = model_dir(cfg, name)
    info = {"dane_sha256": digest, "ustawienia_sha256": settings_digest(cfg),
            "model_sha256": file_digest(folder / "weights/last.pt"), "trafnosc_nauki": fit}
    (folder / "model.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def train_type_model(cfg: dict, name: str, digest: str) -> dict:
    """Uczy jeden model od nowa. `model.json` powstaje na końcu, więc przerwana nauka nie daje gotowego modelu."""
    options, folder = cfg["classify"], model_dir(cfg, name)
    if folder.exists():
        shutil.rmtree(folder)
    write_training_set(cfg, name, folder / "dane").to_csv(folder / "obrazki.csv", index=False)
    load_model(options["model"]).train(
        data=str(folder / "dane"), imgsz=options["imgsz"], epochs=options["epochs"], batch=options["batch"],
        device="cpu", seed=cfg["seed"], workers=0, project=str(folder.parent), name=folder.name, exist_ok=True,
        plots=False, verbose=False, auto_augment=None, erasing=0.0, scale=0.0, fliplr=0.5, flipud=0.5,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0)
    results = pd.read_csv(folder / "results.csv", skipinitialspace=True)
    return save_model_info(cfg, name, digest, float(results["metrics/accuracy_top1"].iloc[-1]))


def evaluate_types(cfg: dict) -> pd.DataFrame:
    """Odpowiedź dla każdej ramki z etykiet. Każdy przedmiot ocenia model, który nie widział go w nauce."""
    photos, models, rows = drone_photos(cfg), {}, []
    for variant in VARIANTS:
        selected = [photo for photo in photos.values() if photo.variant == variant]
        for photo in selected:
            for box, number in zip(photo.boxes, photo.objects):
                if number not in models:
                    models[number] = load_model(model_dir(cfg, number) / "weights/last.pt")
                answer, name = classify_object(models[number], photo.image, box, cfg), type_of(cfg, number)
                correct = answer.odpowiedz == name
                result = "poprawna" if correct else UNRECOGNIZED if answer.odpowiedz == UNRECOGNIZED else "bledna"
                scenes = sum(number in other.objects for other in selected)
                rows.append({"zdjecie": f"{photo.scene}_{variant}", "wersja": variant, "scena": photo.scene,
                             "przedmiot": number, "typ": name, "odpowiedz": answer.odpowiedz,
                             "najlepsza": answer.najlepsza, "pewnosc": round(answer.pewnosc, 4), "wynik": result,
                             "punkty": correct / scenes})
    return pd.DataFrame(rows)


def verdict(points: float) -> str:
    """Wniosek według granic ustalonych przed oceną."""
    if points <= NO_ADVANTAGE_UP_TO:
        return "brak przewagi"
    return "lepszy" if points >= BETTER_FROM else "nierozstrzygniety"


def summarize_types(cfg: dict, table: pd.DataFrame) -> pd.DataFrame:
    """Punkty na liczbę przedmiotów obok odpowiadania zawsze najliczniejszą kategorią, osobno dla każdej wersji."""
    types = cfg["classify"]["types"]
    guess, rows = max(types, key=lambda name: len(types[name])), []
    for variant in VARIANTS:
        part = table[table["wersja"] == variant]
        points, counts = float(part["punkty"].sum()), part["wynik"].value_counts()
        objects = part.drop_duplicates("przedmiot")
        rows.append({"wersja": variant, "przedmiotow": len(objects), "punkty": points,
                     "punkty_zgadywania": int((objects["typ"] == guess).sum()), "poprawne": int(counts.get("poprawna", 0)),
                     "bledne": int(counts.get("bledna", 0)), "do_rozpoznania": int(counts.get(UNRECOGNIZED, 0)),
                     "wniosek": verdict(points) if variant == "4k" else ""})
    return pd.DataFrame(rows)
