# Dane

Katalog `data/` jest ignorowany przez git, z dwoma wyjątkami: ten plik i `labels/`.

| Ścieżka | W gicie | Zawartość |
|---|---|---|
| `labels/` | tak | etykiety YOLO, opis scen (`sceny.csv`), przegląd ramek (`przeglad.csv`) i obrysy przedmiotów (`wycinki.csv`, `wycinki_typy.csv`) |
| `dataset/` | nie | zbiór YOLO zbudowany z materiałów i etykiet (`python -m src.pipeline zbior`) |
| `dataset_kafelki/` | nie | kafelki 640×640 do treningu (`python -m src.pipeline kafelki`) |
| `warianty/` | nie | własne warianty zdjęć treningowych (`python -m src.pipeline warianty --zestaw <zestaw>`) |
| `dataset_kafelki_<zestaw>/` | nie | kafelki z wariantami w zbiorze treningowym |
| `typy/` | nie | obrazki do nauki rozpoznawania typu (`python -m src.pipeline typy_dane`) |
| `raw/`, `splits/` | nie | zarezerwowane na kolejne zdjęcia i podziały |

## Etykiety (`labels/`)

- Jeden plik `.txt` na zdjęcie, np. `S3_4k.txt` dla zdjęcia `S3_4k.jpg`.
- Jedna linia to jeden obiekt: `0 x_środka y_środka szerokość wysokość`. Wartości są ułamkami rozmiaru zdjęcia (0–1), więc zapis nie zależy od rozdzielczości. Klasa `0` to `obiekt_obcy`.
- Ramka obejmuje cały widoczny przedmiot bez cienia, z odstępem najwyżej 1 px. Każdą wersję zdjęcia oznaczamy osobno.
- Ramek nie rysujemy na zdjęciach: zdjęcie to zadanie dla modelu, a plik `.txt` to odpowiedź. Ramka wpalona w obraz nauczyłaby model szukać prostokąta, dlatego nie używamy wariantów `*_frame.jpg` z kart.

## Opis scen (`labels/sceny.csv`)

| Kolumna | Znaczenie |
|---|---|
| `scena` | identyfikator kadru (S1–S6) |
| `karta` | karta obiektu w materiałach; FOD_06 i FOD_07 to ten sam kadr z dwoma obiektami |
| `wariant` | `4k` (3840×2160) albo `stream` (ten sam kadr ze strumienia: 1280×720, a dla S1 i S2 3840×2160) |
| `plik` | ścieżka względem `materialy-pasa/` |
| `zbior` | `train`, `val` albo `test` |
| `obiektow` | liczba oznaczonych obiektów na kadrze |

Podział jest po scenie, nie po zdjęciu, żeby ten sam obiekt nie trafił do treningu i testu: train S1, S3, S4, S5; val S2; test S6.

## Przegląd ramek (`labels/przeglad.csv`)

Jeden wiersz na ramkę: `zdjecie`, `obiekt` (numer linii w etykiecie), `przedmiot`, `wynik` (`bez zmian`, `poprawiona`, `dodana`) i `uwagi`. Podgląd wszystkich ramek w powiększeniu tworzy `python -m src.pipeline podglad`.

- Numer karty nie opisuje całego kadru. Na S2 (karta FOD_02) oprócz uszczelki leżą butelka i pachołek, a na S3 i S4 są te same dwa przedmioty: karton FOD-03 i fragment bloczka FOD-04.
- Wąski, czarny przedmiot na S6 to gumowy pasek FOD-06: leży w obszarze zaznaczonym na karcie FOD_06, a jego długość zgadza się ze zdjęciem z linijką (ok. 16 cm). Lista obiektów podaje 11 cm.

## Obrysy przedmiotów (`labels/wycinki.csv`, `labels/wycinki_typy.csv`)

Jeden wiersz na przedmiot wklejany na zdjęcia treningowe. Współrzędne są w pikselach pełnego zdjęcia z miarką (6000×4000).

| Kolumna | Znaczenie |
|---|---|
| `przedmiot` | numer z listy obiektów, np. `FOD-14` |
| `plik` | ścieżka względem `materialy-pasa/` |
| `obrys` | punkty wielokąta wokół przedmiotu |
| `otwory` | wielokąty otworów, przez które widać tło; puste, gdy ich nie ma |

W `wycinki.csv` jest 14 przedmiotów. Pominięte są FOD-02, 06, 07, 19, 20 i 21, bo są lub mogą być na scenach walidacji i testu, FOD-15 (za cienki) i FOD-17 (przezroczysty).

`wycinki_typy.csv` ma te same kolumny i obrysy FOD-02, 06, 07, 19, 20 i 21. Służą tylko do nauki rozpoznawania typu, nigdy do nauki wykrywania.

## Jak powstały etykiety

- Obiekty na 6 kadrach z drona (FOD_01–07) zaznaczono ręcznie, łącznie 11. W grudniu 2026 usunięto z ramek cień i dodano pominiętą uszczelkę FOD-02 na S2. Każdą ramkę sprawdzono wzrokowo na obu wersjach zdjęcia.
- Zdjęć `clean` nie używamy jako przykładów bez obiektu: są retuszowane (w miejscu obiektu widać rozmytą łatę).
- Dłuższy bok obiektu ma od 11 do 35 px na zdjęciu 3840 px. Śruby z FOD_05 (około 10 px) nie widać bez wskazówki z karty.
