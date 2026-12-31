# Uruchomienie notebooka

Notebook `notebooks/projekt_yolo.ipynb` pokazuje cały przebieg: dane, kafelki, wykrywanie, próg, porównanie wariantów, rozpoznawanie typu i wyniki. Nie uczy modeli i nie powtarza oceny końcowej, więc można go uruchamiać wielokrotnie.

## Co jest potrzebne

| Element | Gdzie | Gdy go brakuje |
|---|---|---|
| Python 3.9 lub nowszy | w systemie | instalacja z python.org |
| Zdjęcia prowadzącego | `materialy-pasa/` w katalogu projektu | notebook zatrzyma się w sekcji 3 |
| Wagi modelu douczonego | `runs/ocena1_bez_cienia/weights/best.pt` | notebook pokaże tylko model bazowy |
| Wagi modelu bazowego | `yolo11n.pt` | pobiorą się same, potrzebny internet |

Zdjęć i wag nie ma w repozytorium. Na innym komputerze trzeba skopiować katalogi `materialy-pasa/` (ok. 1,8 GB) i `runs/ocena1_bez_cienia/`.

## Najprostszy sposób

1. Otwórz terminal i przejdź do katalogu projektu: `cd <katalog projektu>`.
2. Uruchom skrypt: `./scripts/uruchom.sh` (Windows: `scripts\uruchom.bat`).
3. Poczekaj, aż notebook otworzy się w przeglądarce. Pierwsze uruchomienie trwa dłużej, bo instaluje biblioteki.
4. W menu Jupytera wybierz **Run → Run All Cells**.
5. Przewiń od góry do dołu. Całość liczy się kilkanaście sekund na MacBooku, bez karty graficznej.

Zakończenie: `Ctrl+C` w terminalu, potem `y`.

## Bez skryptu

Gdy środowisko `.venv` już istnieje, wystarczy:

```bash
.venv/bin/python -m notebook notebooks/projekt_yolo.ipynb
```

Windows:

```bat
.venv\Scripts\python.exe -m notebook notebooks\projekt_yolo.ipynb
```

## W VS Code

1. Zainstaluj rozszerzenia Python i Jupyter.
2. Otwórz cały katalog projektu, a potem `notebooks/projekt_yolo.ipynb`.
3. Kliknij **Select Kernel → Python Environments** i wybierz `.venv`.
4. Kliknij **Run All**.

## Sprawdzenie bez przeglądarki

```bash
.venv/bin/python -m nbconvert --to notebook --execute notebooks/projekt_yolo.ipynb --output-dir /tmp
```

Wynik trafia do `/tmp/projekt_yolo.ipynb`, a notebook w projekcie się nie zmienia.

## Co powinno się pojawić

- **Sekcja 3:** liczba zdjęć i zbliżenie przedmiotu w kafelku i po zmniejszeniu zdjęcia.
- **Sekcje 5 i 6:** scena S2 z ramkami obu modeli. Douczony znajduje 2 z 3 przedmiotów, bazowy 1 z 3.
- **Sekcja 7:** wybór progu 0,50, porównanie wariantów i rozpoznawanie typu (2 z 9 na zdjęciach 4K).
- **Sekcja 8:** ocena końcowa. Na zdjęciu 4K model douczony znalazł 1 z 2 przedmiotów.

Komórki z sekcji 5 nadpisują obrazy i tabelę demonstracji (`results/detekcja_demo_*.png`, `results/detekcje_demo.csv`). Wyników ocen nie zmieniają.

## Typowe problemy

| Objaw | Rozwiązanie |
|---|---|
| `Brak katalogu materiałów` | skopiuj zdjęcia do `materialy-pasa/` |
| `Brak wag modelu douczonego` | skopiuj `runs/ocena1_bez_cienia/`; bez tego działa sam model bazowy |
| `ModuleNotFoundError` | wybrano zły kernel: wskaż Pythona z `.venv` albo uruchom skrypt |
| `Permission denied` przy skrypcie | `chmod +x scripts/uruchom.sh` |
| Przeglądarka się nie otwiera | skopiuj z terminala adres zaczynający się od `http://localhost:` |
| Projekt przeniesiono do innego katalogu i `.venv` nie działa | usuń `.venv` i uruchom skrypt ponownie |

## Przed zapisaniem w Git

Po uruchomieniu notebook zawiera zdjęcia prowadzącego, a tych nie dodajemy do repozytorium. Jeśli nic w nim nie zmieniono, przywróć wersję z repozytorium:

```bash
git restore notebooks/projekt_yolo.ipynb
```

To polecenie usuwa też własne zmiany w notebooku. Aby je zachować, przed commitem wyczyść wyniki: **Edit → Clear Outputs of All Cells** i zapisz plik.
