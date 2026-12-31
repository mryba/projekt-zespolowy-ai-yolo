# Wykrywanie obiektów obcych na pasie startowym (YOLO)

Projekt realizowany w ramach przedmiotu „Projekt zespołowy” (V semestr informatyki, 2026/2027). Program analizuje zdjęcia nawierzchni pasa startowego i wskazuje na nich obiekty obce (FOD, *Foreign Object Debris*), czyli przedmioty, które nie powinny się tam znajdować. Do detekcji używamy modelu YOLO.

Autorzy: Marcin Ryba, Magdalena Hus.

## Cel

Pas startowy jest bezpieczny tylko wtedy, gdy nie leżą na nim obce przedmioty, takie jak śruby, puszki czy butelki. Docelowo wizja zakłada przelot drona wzdłuż pasa i automatyczną analizę zdjęć. Gdy system znajdzie obiekt, zgłasza alert z jego położeniem, aby można było go szybko usunąć.

Projekt rozwijamy w dwóch warstwach:

1. **Wykrycie obiektu obcego.** Odpowiada na pytanie, czy na zdjęciu jest obiekt obcy i w którym miejscu obrazu. To zakres bieżących prac.
2. **Rozpoznanie obiektu.** Określenie, co to za przedmiot. W tym projekcie w ograniczonej formie: eksperyment na grubych kategoriach (patrz Zakres). Pełne rozpoznawanie poszczególnych klas wymaga znacznie większego zbioru.

## Zakres

W zakresie projektu:

- Wykrywanie [obiektu obcego](docs/slownik.md#fod-obiekt-obcy) na zdjęciu pasa startowego modelem [YOLO](docs/slownik.md#yolo), z jedną klasą „obiekt obcy”.
- Eksperyment rozpoznawania na grubych kategoriach (poziom 2): kilka szerokich kategorii materiału lub typu przedmiotu zamiast pojedynczych klas, na oknach wokół wykrytych obiektów. Eksperyment jest mały i dobrany do obecnego zbioru danych, a jego wyniki mają charakter orientacyjny.
- Podstawową jednostką analizy jest pojedynczy obraz: zdjęcie albo klatka wyodrębniona z nagrania.
- Wynik detekcji: ramka wokół obiektu, pewność, zapis do CSV oraz obrazy z naniesionymi ramkami.
- Położenie obiektu: identyfikator zdjęcia i ramka w pikselach.
- Podział danych na poziomie obiektu lub nagrania, jeden ustalony zbiór testowy, dobór progów na zbiorze walidacyjnym.
- Ewaluacja (poziom obrazu i lokalizacja) oraz eksperyment z [progiem pewności](docs/slownik.md#próg-pewności).
- Szkielet alertu: schemat informacji przekazywanej po wykryciu obiektu.
- Dokumentacja: opis metody i eksperymentu oraz słownik pojęć.

## Poza zakresem

Rzeczy, które świadomie pomijamy w tym projekcie, a które zostają jako możliwy dalszy rozwój:

- Pełne rozpoznawanie poszczególnych klas obiektów (np. śruba, puszka, butelka, 22 osobne klasy). Przy 1–3 zdjęciach na obiekt i podziale po obiekcie zbiór jest na to za mały.
- Analiza strumienia wideo w czasie rzeczywistym oraz agregacja wyników w czasie.
- Przeliczanie położenia na metry. Wysokość lotu bywa różna (np. 15, 20 lub 25 m), a w plikach nie ma metadanych.
- Pozycja obiektu na pasie (początek i koniec pasa, odległość).
- Sterowanie dronem, w tym powrót w miejsce wykrycia i zdjęcia z innej płaszczyzny.
- Raport z lotu z listą obiektów rozpoznanych i oczekujących na rozpoznanie.
- Implementacja innych metod niż YOLO.

## Metoda

- **Model:** mały model YOLO (Ultralytics), wstępnie wytrenowany i douczany na jednej klasie „obiekt obcy”. Zbiór jest niewielki, dlatego korzystamy z [transfer learningu](docs/slownik.md#transfer-learning) zamiast uczyć sieć od zera.
- **Podział danych:** na zbiory treningowy, walidacyjny i testowy dzielimy po obiekcie (`FOD_xx`), a nie po pojedynczym zdjęciu. Dzięki temu ten sam obiekt nie trafia jednocześnie do treningu i testu. Klatki z tego samego nagrania również nie są dzielone między zbiory, także po [augmentacji](docs/slownik.md#augmentacja).
- **Eksperyment:** badamy wpływ progu pewności detekcji na liczbę poprawnych i błędnych wykryć. Punktem odniesienia jest ten sam model bez douczania.
- **Ewaluacja:** decyzja na poziomie obrazu ([TP, FP, TN, FN](docs/slownik.md#tp-fp-tn-fn), [precision](docs/slownik.md#precision), [recall](docs/slownik.md#recall), [F1](docs/slownik.md#f1)) oraz lokalizacja obiektu ([IoU](docs/slownik.md#iou)). Progi dobieramy na zbiorze walidacyjnym, a nie na teście. Szczególną wagę ma recall, bo przeoczony obiekt jest groźniejszy niż fałszywy alarm.

Czy YOLO będzie na końcu najlepszym wyborem, pokażą wyniki. Wymagania przedmiotu zakładają jeden ustalony zbiór testowy oraz uzgodnione zasady organizacji danych i zapisu wyników, aby rezultaty różnych metod można było porównać.

## Dane

Materiały pochodzą z trzech źródeł (katalog `materialy-pasa/`, poza repozytorium):

- **Zdjęcia z drona** (`Karty obiektów FOD/FOD_xx/raw_graphics/`): widok z góry, wysokość lotu podana na karcie, 3840×2160. Dla każdej sceny jest wersja bez obiektu (`clean`), z obiektem (`4k`) i klatka ze strumienia 720p (`stream`). Kadry pochodzą z różnych miejsc pasa. Karty z grafikami mają obiekty FOD_01–07, karta FOD_20 nie zawiera grafik.
- **Zdjęcia obiektów na pasie** (ground truth): 33 zdjęcia z telefonów, z bliska.
- **Zdjęcia obiektów z miarką**: 22 zdjęcia z aparatu wraz z opisem i wymiarami obiektów (`lista_fod.docx`).

Obiektów jest 22 (`FOD_01`–`FOD_22`). Zdjęcia nie zawierają adnotacji (ramek), a w plikach z drona nie ma metadanych o pozycji ani wysokości, dlatego ramki wokół obiektów przygotowujemy samodzielnie. Etykiety dla 6 kadrów z drona (11 obiektów; FOD_06 i FOD_07 to ten sam kadr) są w `data/labels/`. Format i sposób przygotowania opisuje [data/README.md](data/README.md).

## Status

- Szkielet projektu, konfiguracja i notebook z przebiegiem od danych do wyników modelu bazowego i douczonego.
- Etykiety bez cienia dla 6 scen z drona (11 obiektów) i trening YOLO na kafelkach. Próg pewności 0,5 wybrano na walidacji.
- Ocena końcowa na jednej scenie testowej z 2 obiektami: na zdjęciu 4K model douczony znalazł jeden (precision 1,0, recall 0,5), a bazowy żadnego. Na zdjęciu ze strumienia żaden model nic nie znalazł. Wynik jest orientacyjny; szczegóły i ograniczenia: [docs/metoda_i_eksperyment.md](docs/metoda_i_eksperyment.md).
- Własne warianty zdjęć (przekształcenia i wklejone przedmioty) nie poprawiły wyniku: na walidacji najlepszy zestaw dorównał odniesieniu, a na scenie testowej nie znalazł żadnego z 2 przedmiotów. Model był niedouczony (6 epok zamiast 40 przy tej samej liczbie kroków), więc wynik nie przekreśla metody.
- Rozpoznawanie typu w 5 szerokich kategoriach działa, ale nie jest lepsze od zgadywania: 2 z 9 przedmiotów na zdjęciach 4K wobec 3 z 9 przy odpowiadaniu zawsze „plastik”.
- Dalszy krok: powtórzyć trening na mocniejszym sprzęcie (GPU) i większej liczbie zdjęć, z nową sceną testową.
- Wyniki `results/proba1_kafelki/` są próbne: próg sprawdzano tam na scenie testowej.
- Do zrobienia: więcej danych, ewaluacja na poziomie obrazu.

## Uruchomienie

Wymagany jest Python 3.9 lub nowszy (zalecane 3.10–3.12). Komendy wpisujemy w terminalu, w katalogu głównym projektu. Materiały ze zdjęciami (`materialy-pasa/`) nie są częścią repozytorium i trzeba je skopiować osobno.

```bash
git clone https://github.com/mryba/projekt-zespolowy-ai-yolo.git
cd projekt-zespolowy-ai-yolo
```

### Szybki start (skrypt)

Skrypt tworzy środowisko `.venv` (jeśli go brak), instaluje zależności i uruchamia notebook. Można go uruchamiać wielokrotnie.

| System | Komenda |
|---|---|
| macOS, Linux | `./scripts/uruchom.sh` |
| Windows (cmd lub PowerShell) | `scripts\uruchom.bat` |

Jeśli skrypt nie ma uprawnień do uruchomienia (macOS, Linux): `chmod +x scripts/uruchom.sh`.

### Co robią komendy (ręcznie)

| Krok | Komenda (macOS, Linux) | Opis |
|---|---|---|
| 1 | `python3 -m venv .venv` | Tworzy środowisko wirtualne w folderze `.venv`, czyli izolowaną kopię Pythona. Biblioteki projektu nie mieszają się z systemowymi. |
| 2 | `source .venv/bin/activate` | Włącza to środowisko w bieżącym terminalu. Na początku linii pojawia się `(.venv)`. |
| 3 | `pip install -r requirements.txt` | Instaluje biblioteki z pliku `requirements.txt` (`-r` oznacza „czytaj z pliku”). Pobieranie jest duże, bo `ultralytics` wymaga PyTorch. |
| 4 | `jupyter notebook notebooks/projekt_yolo.ipynb` | Uruchamia lokalny serwer Jupyter i otwiera notebook w przeglądarce. Zatrzymanie: `Ctrl+C` w terminalu. |

Kroki 1–2 można połączyć operatorem `&&` (druga komenda wykona się tylko po powodzeniu pierwszej).

### macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/projekt_yolo.ipynb
```

Jeśli brakuje Pythona: instalator z python.org albo `brew install python`.

### Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/projekt_yolo.ipynb
```

Na Debianie i Ubuntu może brakować modułu `venv`: `sudo apt install python3-venv python3-pip`. Domyślnie instalowany jest PyTorch z obsługą CUDA, więc pobieranie jest większe (kilka GB).

### Windows

Na Windowsie używamy `python` (lub `py`) zamiast `python3`, a komendy wpisujemy osobno.

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook notebooks\projekt_yolo.ipynb
```

Jeśli aktywacja zgłasza zablokowane skrypty, jednorazowo: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Wiersz poleceń (cmd):

```bat
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
jupyter notebook notebooks\projekt_yolo.ipynb
```

### Po uruchomieniu

- Jeśli przeglądarka się nie otworzy, należy skopiować adres `http://localhost:8888/...?token=...` z terminala.
- Wyłączenie środowiska: `deactivate`. Przy kolejnym uruchomieniu wystarczy aktywacja (krok 2) i krok 4, instalacji nie powtarzamy.
- Instrukcja krok po kroku, VS Code i typowe problemy: [docs/uruchomienie_notebooka.md](docs/uruchomienie_notebooka.md).
- Sprawdzenie bez przeglądarki:

```bash
jupyter nbconvert --to notebook --execute notebooks/projekt_yolo.ipynb --output-dir /tmp
```

## Trening i ocena (etykiety → wyniki)

Dłuższy bok obiektu ma od 11 do 35 px na zdjęciu 3840×2160. Po zmniejszeniu całego zdjęcia do rozmiaru wejścia modelu znikałyby, dlatego zdjęcia tniemy na kafelki 640×640 w pełnej rozdzielczości (z zakładką 128 px) i na nich trenujemy oraz wykrywamy. Parametry są w `config.yaml` (sekcje `tiles` i `train`).

Wymagane: materiały w `materialy-pasa/` i aktywne środowisko `.venv`. Komendy z katalogu głównego projektu:

| Krok | Komenda | Wynik |
|---|---|---|
| 0. Podgląd etykiet | `python -m src.pipeline podglad` | `results/podglad_etykiet/`: powiększenie każdej ramki |
| 1. Zbiór | `python -m src.pipeline zbior` | `data/dataset/`: zdjęcia z materiałów i etykiety z `data/labels/`, podział train/val/test po scenie |
| 2. Kafelki | `python -m src.pipeline kafelki` | `data/dataset_kafelki/`: kafelki z przeliczonymi ramkami |
| 3. Trening | `python -m src.pipeline trening` | `runs/<nazwa>/weights/best.pt` i wykresy przebiegu |
| 4. Próg | `python -m src.pipeline prog` | `results/<nazwa>/prog_walidacja.csv` i `prog.json`: tabela progów na walidacji i wybrany próg |
| 5. Ocena końcowa | `python -m src.pipeline ocena` | `results/<nazwa>/ocena_koncowa.csv`: wynik modelu douczonego i bazowego na scenie testowej |

`<nazwa>` to `train.name` z `config.yaml`. `python -m src.pipeline wszystko` wykonuje kroki 1–4. Ocenę końcową uruchamia się osobno i tylko raz: gdy wynik istnieje, kroki 3–5 odmawiają pracy, a nowy przebieg wymaga innej nazwy. Obecny przebieg `ocena1_bez_cienia` jest zamknięty. Trening na CPU trwał ok. 15 minut (MacBook, 8 rdzeni); na Macu z Apple Silicon można ustawić `device: mps` w `config.yaml`.

### Własne warianty zdjęć

`<zestaw>` to `przeksztalcenia` albo `wklejki`. Ustawienia są w `config.yaml` (sekcja `augment`), wyniki trafiają do `results/aug_<zestaw>/`.

| Krok | Komenda | Wynik |
|---|---|---|
| 1. Wycinki | `python -m src.pipeline wycinki` | `results/podglad_wariantow/wycinki.png`: przedmioty wycięte według `data/labels/wycinki.csv` |
| 2. Warianty | `python -m src.pipeline warianty --zestaw <zestaw>` | `data/warianty/<zestaw>/` i podgląd w `results/podglad_wariantow/` |
| 3. Akceptacja | `python -m src.pipeline zatwierdz --zestaw <zestaw>` | zgoda na trening po obejrzeniu podglądu; zmiana zestawu ją unieważnia |
| 4. Trening | `kafelki`, `trening` i `prog` z opcją `--zestaw <zestaw>` | jak wyżej, dla wybranego zestawu |
| 5. Porównanie | `python -m src.pipeline porownanie` | `results/porownanie_wariantow.csv`: wszystkie przebiegi i zestaw wybrany na walidacji |
| 6. Ocena | `python -m src.pipeline ocena --zestaw <wybrany>` | jednorazowa ocena na scenie testowej; potem ponownie `porownanie` |

Ocena zestawu `wklejki` już się odbyła, więc krok 6 odmawia pracy.

### Rozpoznawanie typu

Ustawienia są w `config.yaml` (sekcja `classify`). `enabled: false` wyłącza typ, a obiekt ma wtedy status „wykryty”.

| Krok | Komenda | Wynik |
|---|---|---|
| 1. Obrazki | `python -m src.pipeline typy_dane` | `data/typy/` i podgląd w `results/podglad_typow/` |
| 2. Akceptacja | `python -m src.pipeline typy_zatwierdz` | zgoda na naukę po obejrzeniu podglądu |
| 3. Nauka | `python -m src.pipeline typy_trening` | `runs/typy_<model>/`: 9 modeli do oceny i `demo` |
| 4. Ocena | `python -m src.pipeline typy_ocena` | `results/typy/ocena_typow.csv` i `podsumowanie.csv` |
| 5. Demonstracja | `python -m src.pipeline typy_demo` | `results/typy/demo_S2.csv` i obrazy w `results/podglad_typow/` |

Ocena typów już się odbyła, więc kroki 1–4 odmawiają pracy. Nowa ocena wymaga innego `classify.run_prefix`.

Testy: `python -m pytest`. Nie potrzebują materiałów ani wag modelu.

Jeśli projekt leży w folderze synchronizowanym z iCloud (np. `Documents` na macOS), odczyt plików potrafi zwolnić trening wielokrotnie. Najlepiej trzymać repozytorium poza takim folderem albo włączyć „Zachowaj pobrane” dla jego katalogu.

## Struktura repozytorium

| Ścieżka | Zawartość |
|---|---|
| `config.yaml` | parametry: ścieżki, model, progi, podział danych |
| `requirements.txt` | zależności |
| `scripts/` | skrypty uruchomieniowe: `uruchom.sh` (macOS, Linux) i `uruchom.bat` (Windows) |
| `notebooks/projekt_yolo.ipynb` | notebook z całym przebiegiem (9 sekcji) |
| `src/` | kod: `data`, `augment`, `detect`, `type_data`, `classify`, `report`, `evaluate`, `experiment`, `config`; `pipeline` uruchamia trening i ocenę krok po kroku |
| `tests/` | testy pytest |
| `data/labels/` | etykiety YOLO, opis scen (`sceny.csv`), przegląd ramek (`przeglad.csv`) i obrysy przedmiotów do wklejania (`wycinki.csv`, `wycinki_typy.csv`) |
| `data/`, `results/` | pozostałe dane i wyniki, poza gitem; z wyników w gicie są tylko podsumowania liczbowe przebiegów |
| `docs/` | dokumentacja projektu (poniżej) |

## Dokumentacja

- [docs/slownik.md](docs/slownik.md): słownik pojęć z formalnymi definicjami i bibliografią.
- [docs/metoda_i_eksperyment.md](docs/metoda_i_eksperyment.md): zarys metody i eksperymentu.
- [docs/uruchomienie_notebooka.md](docs/uruchomienie_notebooka.md): jak uruchomić notebook.
