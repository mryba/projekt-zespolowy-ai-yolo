# Metoda i eksperyment (zarys pod sprawozdanie)

## Cel
Wykryć obcy obiekt na zdjęciu pasa startowego i wskazać jego położenie: zdjęcie i ramka w pikselach (poziom 1). Rozpoznawanie grubych kategorii to poziom 2, mały eksperyment (patrz niżej).

## Dane
Trzy źródła: zdjęcia z drona (karty obiektów: `clean`, `4k`, `stream`, widok z góry, wysokość podana na karcie), 33 zdjęcia obiektów na pasie z telefonów (ground truth) oraz 22 zdjęcia z miarką z aparatu z opisem i wymiarami. Obiektów jest 22. Brak adnotacji w materiałach roboczych. Podział po obiekcie/scenie lub nagraniu.

## Metoda
YOLO (Ultralytics), mały model wstępnie wytrenowany, douczony na jednej klasie „obiekt obcy". Punkt odniesienia: ten sam model bez douczania.

## Eksperyment
Wpływ progu pewności na TP, FP, FN, precision, recall, F1. Lokalizacja: IoU. Priorytet: recall.

Zasady oceny:
- Przedmiot jest wykryty, gdy IoU ramki modelu i etykiety wynosi co najmniej 0,5.
- Próg pewności wybieramy tylko na walidacji (S2): najwyższy recall, przy remisie wyższa precision, potem wyższy próg. TP, FP i FN sumujemy z obu wersji zdjęcia.
- Zbiór testowy (S6) oceniamy raz, z wybranym progiem. Model douczony i bazowy dostają te same kafelki i ten sam próg. Każde wykrycie modelu bazowego liczy się jako „obiekt obcy”, niezależnie od klasy.
- Wyniku końcowego nie nadpisujemy. Ponowna ocena wymaga nowej nazwy przebiegu (`train.name`) i opisania tutaj powodu.

## Własne warianty zdjęć
Porównujemy trzy przebiegi: bez własnych wariantów (`ocena1_bez_cienia`), z przekształceniami (`aug_przeksztalcenia`) oraz z tymi samymi przekształceniami i wklejonymi przedmiotami (`aug_wklejki`). Warianty powstają tylko ze scen treningowych S1, S3, S4 i S5: po 3 z każdego z 8 zdjęć, razem 24 w zestawie. Oryginały zostają w treningu, a walidacja i test się nie zmieniają.

- **Przekształcenia:** jasność ±20%, kontrast ±30%, szum, lekkie rozmycie, obrót do 2° i losowe powiększenie do 20% (razem z kadrowaniem po obrocie do ok. 26%). Ramki są przeliczane razem ze zdjęciem.
- **Wklejki:** po 2 na wariant, z 14 przedmiotów wyciętych ze zdjęć z miarką. Obrysy są w `data/labels/wycinki.csv`. Wielkość wynika z linijki na zdjęciu i skali sceny (ok. 1,55 px na cm przy szerokości 3840 px).
- **Cień:** prosty, w kierunku cieni na danej scenie, poza ramką. Na S5 cieni nie widać, więc wklejki też ich nie mają.
- **Pominięte przedmioty:** FOD-02, 06, 07, 19, 20 i 21, bo są lub mogą być na scenach walidacji i testu, FOD-15 (za cienki) i FOD-17 (przezroczysty).
- **Długość nauki:** ok. 480 kroków w każdym przebiegu. Liczba epok, mozaika, rozgrzewka i cierpliwość są przeliczone w tej samej proporcji.
- **Wybór zestawu:** na walidacji, najpierw recall, potem precision, przy remisie prostszy zestaw. Tylko wybrany zestaw oceniamy na S6, jeden raz.

## Eksperyment dodatkowy: rozpoznawanie na grubych kategoriach (poziom 2)
Zamiast 22 osobnych klas stosujemy kilka szerokich kategorii, aby każda miała kilka przykładów. Eksperyment jest mały i orientacyjny. Wejściem są wycinki wykrytych obiektów, wyjściem kategoria albo „do rozpoznania”.

Robocze przypisanie obiektów do kategorii (do potwierdzenia):

| Kategoria | Obiekty |
|---|---|
| metal | FOD-05, 08, 11, 12 |
| plastik | FOD-01, 10, 15, 16, 21 |
| butelka | FOD-19, 20 |
| guma | FOD-02, 06 |
| folia i tkanina | FOD-13, 14, 17, 22 |
| drewno, karton, kamień, beton | FOD-03, 04, 07, 09, 18 |

Podział po obiekcie, jak w poziomie 1. Ograniczenie: dla obiektów spoza tych kategorii model nie ma właściwej odpowiedzi, dlatego wynik musi dopuszczać „do rozpoznania”. Jest to punkt do uzgodnienia z prowadzącym.

## Wyniki
Przebieg `ocena1_bez_cienia`: YOLO11n, 40 epok, trening na S1, S3, S4 i S5, etykiety bez cienia. Trening używał domyślnych przekształceń Ultralytics (m.in. mozaika, zmiany kolorów i skali, odbicie w poziomie), ale nie własnych wariantów zdjęć.

Dobór progu na walidacji (1 scena, 3 obiekty na 2 zdjęciach):

| Próg | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| 0,05 | 4 | 14 | 2 | 0,222 | 0,667 | 0,333 |
| 0,10 | 4 | 10 | 2 | 0,286 | 0,667 | 0,400 |
| 0,25 | 4 | 3 | 2 | 0,571 | 0,667 | 0,615 |
| **0,50** | 4 | 0 | 2 | 1,000 | 0,667 | 0,800 |
| 0,75 | 1 | 0 | 5 | 1,000 | 0,167 | 0,286 |

Wybrany próg: 0,5. Wyższy próg usuwał fałszywe alarmy bez utraty trafień aż do 0,5; przy 0,75 model gubi większość przedmiotów. Uszczelki (6 × 11 px na białym pasie) model nie znalazł przy żadnym progu.

Ocena końcowa na teście (1 scena, 2 obiekty, próg 0,5):

| Zdjęcie | Model | TP | FP | FN | Precision | Recall | F1 | IoU: pasek, kamień |
|---|---|---|---|---|---|---|---|---|
| S6, 4K | douczony | 1 | 0 | 1 | 1,000 | 0,500 | 0,667 | 0; 0,646 |
| S6, 4K | bazowy | 0 | 0 | 2 | 0 | 0 | 0 | 0; 0 |
| S6, strumień | douczony | 0 | 0 | 2 | 0 | 0 | 0 | 0; 0 |
| S6, strumień | bazowy | 0 | 0 | 2 | 0 | 0 | 0 | 0; 0 |

IoU równe 0 oznacza, że przy progu 0,5 żadne wykrycie nie pokrywa się z przedmiotem. Pliki: `results/ocena1_bez_cienia/`.

Wcześniejszy przebieg `proba1_kafelki` był próbny: próg sprawdzano na scenie testowej, ramki obejmowały cień, a model bazowy oceniano na całym zmniejszonym zdjęciu. Jego wyników nie porównujemy wprost z powyższymi.

### Porównanie własnych wariantów zdjęć
Walidacja (S2, 3 obiekty na 2 zdjęciach), każdy przebieg z własnym progiem:

| Przebieg | Przedmioty w treningu | Kafelki | Epoki | Kroki | Próg | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bez własnych wariantów | 4 | 96 | 40 | 480 | 0,50 | 4 | 0 | 2 | 1,000 | 0,667 | 0,800 |
| przekształcenia | 4 | 392 | 10 | 490 | 0,25 | 4 | 2 | 2 | 0,667 | 0,667 | 0,667 |
| **przekształcenia i wklejki** | 14 | 604 | 6 | 456 | 0,25 | 4 | 0 | 2 | 1,000 | 0,667 | 0,800 |

Test (S6, 2 obiekty), jedna ocena wybranego zestawu:

| Przebieg | Próg | 4K: TP / FP / FN | 4K: recall | 4K: F1 | Strumień: TP / FP / FN | Strumień: recall |
|---|---|---|---|---|---|---|
| bez własnych wariantów | 0,50 | 1 / 0 / 1 | 0,500 | 0,667 | 0 / 0 / 2 | 0 |
| przekształcenia i wklejki | 0,25 | 0 / 0 / 2 | 0 | 0 | 0 / 0 / 2 | 0 |

Kontrola po ocenie, bez użycia S6: pewność wykrycia 12 prawdziwych obiektów na zdjęciach treningowych (najwyższa pewność ramki z IoU co najmniej 0,5; brak wykrycia to 0).

| Przebieg | Średnia pewność | Pewność co najmniej 0,50 | Pewność co najmniej 0,25 |
|---|---|---|---|
| bez własnych wariantów | 0,64 | 10 z 12 | 10 z 12 |
| przekształcenia i wklejki | 0,41 | 4 z 12 | 9 z 12 |

Z 48 wklejek model wykrywa przy progu 0,25 tylko 28, a czarnej tkaniny (FOD-14), gałęzi (FOD-09) i śruby (FOD-05) ani razu. Model z wklejkami jest więc niedouczony: słabiej rozpoznaje nawet zdjęcia, na których się uczył.

Zestawu z samymi przekształceniami nie oceniano na teście, bo nie został wybrany. Pliki: `results/porownanie_wariantow.csv`, `results/aug_przeksztalcenia/`, `results/aug_wklejki/`.

## Ograniczenia
Mało zdjęć, brak adnotacji (przygotowujemy je samodzielnie, co ogranicza liczbę i jakość etykiet), zróżnicowana wysokość lotu i brak metadanych w plikach z drona, dlatego położenie to zdjęcie i ramka w pikselach, bez przeliczenia na metry i bez pozycji na pasie.

- Wynik jest orientacyjny: walidacja i test to po jednej scenie, z 3 i 2 obiektami.
- Scena S6 była oglądana przy próbnym sprawdzaniu progów, więc nie jest w pełni niezależnym testem.
- Scena S2 służy do wyboru najlepszej epoki treningu i progu, więc wynik walidacji może być zawyżony.
- Granice śruby na S5 i prawa krawędź przedmiotu na S1 są niepewne.
- Przy równej liczbie kroków każde zdjęcie z większego zbioru jest oglądane rzadziej, a zestawy mają mniej epok (10 i 6 zamiast 40) do wyboru najlepszej. Porównanie nie mówi, co dałaby dłuższa nauka.
- Każdy przebieg wykonano raz. Różnica jednego wykrycia może być przypadkowa.
- Wklejki są uproszczone: mają światło ze zdjęcia z bliska, prosty cień i inny odcień niż przedmioty na pasie (widać to na FOD-01). Część małych wklejek ledwo odróżnia się od tła.
- Oceny na poziomie obrazu („pas czysty” albo „wykryto obiekt”) jeszcze nie ma: wymaga zdjęć czystego pasa.

Otwarte: postępowanie z obiektami spoza danych treningowych.

## Wnioski
- Douczenie pomaga: na zdjęciu 4K model douczony znalazł jeden z dwóch przedmiotów, a bazowy żadnego.
- Na zdjęciu ze strumienia, gdzie przedmioty mają 3–8 px, model nie znalazł niczego.
- Model pominął oba czarne, wąskie przedmioty: pasek na S6 i uszczelkę na S2. W treningu takich nie było.
- Własne warianty zdjęć nie poprawiły wyniku. Na walidacji zestaw z wklejkami dorównał odniesieniu, a na teście 4K nie znalazł żadnego z 2 przedmiotów, gdy odniesienie znalazło 1.
- Przy progu 0,50 model z wklejkami wykrył na walidacji 1 z 6, a odniesienie 4 z 6. Najbardziej prawdopodobna przyczyna to za krótka nauka: 6 epok zamiast 40 przy tej samej liczbie kroków. Wskazuje na to niska pewność na zdjęciach treningowych; dłuższego treningu nie wykonano.
- Przy 5 przedmiotach w walidacji i teście nie da się rozstrzygnąć, czy taka augmentacja szkodzi, czy to przypadek.

## Dalsze prace
Wynik na tak małym zbiorze nie przekreśla ani modelu, ani augmentacji. Warto powtórzyć eksperyment:

- na mocniejszym sprzęcie (GPU), z pełną liczbą epok dla większego zbioru i kilkoma powtórzeniami z różnym ziarnem losowości,
- na większej liczbie zdjęć: więcej scen i przedmiotów, zwłaszcza czarnych, wąskich i bardzo małych,
- z nową sceną testową, bo S6 była już użyta do oceny.
