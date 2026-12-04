# Dane

Katalog `data/` jest ignorowany przez git, z dwoma wyjątkami: ten plik i `labels/`.

| Ścieżka | W gicie | Zawartość |
|---|---|---|
| `labels/` | tak | etykiety YOLO i opis scen (`sceny.csv`) |
| `dataset/` | nie | zbiór YOLO zbudowany z materiałów i etykiet (`python -m src.pipeline zbior`) |
| `dataset_kafelki/` | nie | kafelki 640×640 do treningu (`python -m src.pipeline kafelki`) |
| `raw/`, `splits/` | nie | zarezerwowane na kolejne zdjęcia i podziały |

## Etykiety (`labels/`)

- Jeden plik `.txt` na zdjęcie, np. `S3_4k.txt` dla zdjęcia `S3_4k.jpg`.
- Jedna linia to jeden obiekt: `0 x_środka y_środka szerokość wysokość`. Wartości są ułamkami rozmiaru zdjęcia (0–1), więc ta sama ramka pasuje do wersji 4K i 720p. Klasa `0` to `obiekt_obcy`.
- Ramek nie rysujemy na zdjęciach: zdjęcie to zadanie dla modelu, a plik `.txt` to odpowiedź. Ramka wpalona w obraz nauczyłaby model szukać prostokąta, dlatego nie używamy wariantów `*_frame.jpg` z kart.

## Opis scen (`labels/sceny.csv`)

| Kolumna | Znaczenie |
|---|---|
| `scena` | identyfikator kadru (S1–S6) |
| `karta` | karta obiektu w materiałach; FOD_06 i FOD_07 to ten sam kadr z dwoma obiektami |
| `wariant` | `4k` (3840×2160) albo `stream` (ten sam kadr ze strumienia) |
| `plik` | ścieżka względem `materialy-pasa/` |
| `zbior` | `train`, `val` albo `test` |
| `obiektow` | liczba oznaczonych obiektów na kadrze |

Podział jest po scenie, nie po zdjęciu, żeby ten sam obiekt nie trafił do treningu i testu: train S1, S3, S4, S5; val S2; test S6.

## Jak powstały etykiety

- Obiekty na 6 kadrach z drona (FOD_01–07) zaznaczono ręcznie, łącznie 10. Każdą ramkę dociągnięto do brzegów obiektu i sprawdzono wzrokowo na obu wersjach zdjęcia.
- Zdjęć `clean` nie używamy jako przykładów bez obiektu: są retuszowane (w miejscu obiektu widać rozmytą łatę).
- Obiekty mają od 9 do 37 px na zdjęciu 3840 px. Śruby z FOD_05 (około 10 px) nie widać bez wskazówki z karty.
