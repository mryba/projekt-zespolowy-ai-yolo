# Wymagania projektu

Stan na 2026-12-31. Status obejmuje przebiegi `ocena1_bez_cienia`, `aug_przeksztalcenia` i `aug_wklejki` oraz ocenę typów `typy`.

✅ gotowe · 🟡 częściowo · ⬜ do zrobienia

## Cel

Program analizuje zdjęcia lub wybrane klatki nagrań pasa startowego i wskazuje obiekty obce. Projekt ma dwa poziomy:

1. **Wykrycie:** czy na zdjęciu jest obiekt obcy i gdzie. To priorytet.
2. **Rozpoznanie typu:** z jakiej grubej kategorii jest przedmiot. To mały, orientacyjny eksperyment.

## Wymagania funkcjonalne

| ID | Wymaganie | Stan | Uwagi |
|---|---|---|---|
| W-01 | Wczytanie zdjęć i etykiet, konfiguracja parametrów w pliku | ✅ | `config.yaml`, `data/labels/` |
| W-02 | Douczenie gotowego modelu YOLO na jednej klasie „obiekt obcy” | 🟡 | przebieg `ocena1_bez_cienia`: 6 scen, 11 obiektów |
| W-03 | Wynik detekcji: zdjęcie, ramka w pikselach, pewność | ✅ | `src/detect.py` |
| W-04 | Zapis detekcji do CSV i obrazów z ramkami | 🟡 | działa w notebooku dla modelu bazowego i douczonego; `save_detections` do napisania |
| W-05 | Ocena lokalizacji: IoU, TP, FP, FN, precision, recall, F1 | ✅ | `src/evaluate.py` |
| W-06 | Ocena decyzji na poziomie obrazu: TP, FP, TN, FN, precision, recall, F1 | ⬜ | `image_level_metrics`; potrzebne zdjęcia bez obiektów |
| W-07 | Eksperyment: wpływ progu pewności na poprawne i błędne wykrycia | ✅ | tabela na walidacji i wykres w notebooku |
| W-08 | Porównanie modelu douczonego z modelem bazowym | ✅ | jedna scena testowa, te same kafelki i próg |
| W-09 | Dobór progu na walidacji, jednorazowa ocena na teście | ✅ | próg 0,5 wybrany na S2, jedna ocena na S6 |
| W-10 | Rozpoznanie typu w 5 kategoriach z odpowiedzią „do rozpoznania” | ✅ | działa, ale nie jest lepsze od zgadywania: 2 z 9 wobec 3 z 9 (4K) |
| W-11 | Alert: zdjęcie, ramka, pewność, status, kategoria | 🟡 | podłączony w demonstracji na S2 (`results/typy/demo_S2.csv`); bez kroku dla dowolnego zdjęcia |
| W-12 | Własne warianty zdjęć do nauki i porównanie wyników bez nich i z nimi | ✅ | 2 zestawy po 24 warianty; nie poprawiły wyniku, opis w `docs/metoda_i_eksperyment.md` |

## Wymagania dotyczące danych

| ID | Wymaganie | Stan |
|---|---|---|
| D-01 | Podział na trening, walidację i test po obiekcie, scenie lub nagraniu | ✅ dla 6 scen |
| D-02 | Jeden ustalony zbiór testowy | ✅ scena S6 |
| D-03 | Augmentacja tylko w zbiorze treningowym | ✅ warianty tylko z S1, S3, S4 i S5; obowiązuje przy każdej zmianie |
| D-04 | Ramki ściśle wokół przedmiotu | ✅ bez cienia, przegląd w `data/labels/przeglad.csv` |
| D-05 | Klatki z nagrań z identyfikatorem nagrania i numerem klatki lub czasem | ⬜ nagrania niewykorzystane |

Pracujemy tylko na danych z `materialy-pasa/`; ręczne etykiety i warianty zdjęć (augmentację) przygotowujemy sami, bez danych od innych zespołów.

## Typy przedmiotów

Numer jest klasą modelu do rozpoznawania typu. Ten sam podział jest w `config.yaml` (sekcja `classify`).

| Klasa | Kategoria | Obiekty |
|---|---|---|
| 0 | metal | FOD-05, 08, 11, 12 |
| 1 | kamień (z betonem) | FOD-04, 07 |
| 2 | drewno (z kartonem) | FOD-03, 09, 18 |
| 3 | plastik (twardy) | FOD-01, 10, 15, 16, 19, 20, 21 |
| 4 | materiał (guma, folia, tkanina) | FOD-02, 06, 13, 14, 17, 22 |

## Rezultaty do oddania

- Kod z instrukcją instalacji i uruchomienia oraz listą bibliotek i modeli.
- Plik konfiguracyjny i przykład uruchomienia.
- Wyniki liczbowe, wizualizacje i opis eksperymentu.
- Sprawozdanie: cel, dane, metoda, wyniki, wnioski i ograniczenia.
- Prezentacja programu z omówieniem kodu. Obie osoby znają cały kod.

## Poza zakresem

- Rozpoznawanie 22 osobnych klas.
- Analiza wideo w czasie rzeczywistym.
- Położenie w metrach i pozycja na pasie.
- Sterowanie dronem i ponowny nalot na miejsce wykrycia.
- Raport z lotu.
- Metody inne niż YOLO.

## Otwarte pytania

- Jak postępować z obiektami spoza danych treningowych? Do uzgodnienia z prowadzącym.
- Czy notebook ma mieć 6 sekcji i mapę anomalii z gałęzi `notebook-struktura-i-mapa-anomalii`?
