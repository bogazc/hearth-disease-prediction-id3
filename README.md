# Odkrywanie wad serca z wykorzystaniem drzewa decyzyjnego ID3

Projekt z przedmiotu **Komputerowe Wspomaganie Decyzji**. Celem jest analiza zbioru SPECT Heart i zbudowanie klasyfikatora rozpoznającego etykietę diagnozy na podstawie 22 binarnych cech.

## Dane

W notatniku wykorzystywane są dwa pliki wejściowe:

- `data/SPECT.train` – 80 obserwacji,
- `data/SPECT.test` – 187 obserwacji.

Każdy plik zawiera 23 kolumny: `OVERALL_DIAGNOSIS` (etykieta klasy) oraz cechy `F1`–`F22`. W notatniku przyjęto interpretację `0` jako norma i `1` jako wada serca. Cechy wejściowe mają wartości binarne `0/1`.

**Ważna właściwość danych:** zbiory mają różne proporcje klas. W treningowym znajduje się 40 przypadków klasy 0 i 40 klasy 1, natomiast w testowym 15 przypadków klasy 0 i 172 klasy 1 (ok. 92%). Ma to znaczenie podczas interpretacji wyników ewaluacji.

## Struktura projektu

```text
spect-hearth/
├── data/
│   ├── SPECT.train
│   └── SPECT.test
├── figures/            # wykresy zapisywane przez notatnik (01_…png – 11_…png)
├── projekt_id3.ipynb
├── requirements.txt    # biblioteki potrzebne do uruchomienia notatnika
└── README.md
```

## Uruchomienie

Projekt powstał na **Pythonie 3.14**. Wersje bibliotek w `requirements.txt` są przypięte, więc na starszym Pythonie część z nich może się nie zainstalować.

1. Pobierz repozytorium:

   ```bash
   git clone https://github.com/bogazc/hearth-disease-prediction-id3.git
   cd hearth-disease-prediction-id3
   ```

2. Zainstaluj biblioteki (najlepiej w środowisku wirtualnym):

   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   # source .venv/bin/activate     # Linux / macOS
   pip install -r requirements.txt
   ```

3. Otwórz notatnik i uruchom wszystkie komórki po kolei (*Run → Run All Cells*):

   ```bash
   jupyter notebook projekt_id3.ipynb
   ```

Notatnik trzeba uruchamiać z głównego katalogu projektu, bo wczytuje dane ze ścieżki względnej `data/`. Wykresy zapisują się w katalogu `figures/`. Najdłużej trwa dobór hiperparametrów (sekcja 8).

## Przebieg projektu – opis sekcji notatnika

| Sekcja | Co zostało użyte i dlaczego? | Co pokazano? |
|---|---|---|
| **1. Import bibliotek i konfiguracja** | `NumPy`, `pandas`, `matplotlib`, `seaborn` i moduły `scikit-learn`. Ustalono ziarno losowości, nazwę zmiennej decyzyjnej, listę cech oraz funkcję zapisującą wykresy do katalogu `figures/`. | Przygotowano środowisko do analizy, wizualizacji, trenowania i oceny modelu. |
| **2. Wczytanie danych** | `pandas.read_csv()` oraz nadanie nazw kolumn. | Wczytano 80 rekordów treningowych i 187 testowych (oryginalny podział UCI); każdy zbiór ma 22 cechy i jedną etykietę. |
| **3. Kontrola danych** | `info()`, sprawdzanie braków, duplikatów, unikalnych wartości i statystyki opisowe. | W obu zbiorach nie ma brakujących wartości, a dane są binarne. Wykryto 15 duplikatów w treningu i 16 w teście; nie zostały one usunięte (mogą to być różni pacjenci). |
| **4. Wartości odstające i nietypowe obserwacje** | Reguła IQR oraz sprawdzenie rekordów, w których wszystkie cechy mają wartość 0. | Dla cech 0/1 reguła IQR oznacza jako odstające po prostu rzadkie jedynki, więc niczego nie usunięto. Rekordów z samymi zerami jest 14 w treningu (12 klasy 0, 2 klasy 1) i 11 w teście (7 klasy 0, 4 klasy 1). |
| **5. Eksploracyjna analiza danych (EDA)** | Wykresy rozkładu klas, udziałów jedynek w cechach, porównanie cech pomiędzy klasami i macierz korelacji. | Pokazano zrównoważenie klas w treningu oraz silną nierównowagę w teście. U chorych jedynki występują częściej, szczególnie dla F13. Część cech jest silnie skorelowana, m.in. F1–F5 (0,87), F1–F10 (0,84), F9–F14 (0,80). |
| **6. Przygotowanie danych do modelowania** | Wydzielenie `X` i `y`, konwersja na typ całkowitoliczbowy, kontrola wartości binarnych oraz porównanie modelu bez skalowania z `MinMaxScaler` i `StandardScaler`. | Przygotowano macierze cech o wymiarach 80×22 i 187×22. Skalowanie nie zmienia cech w węzłach, topologii drzewa ani predykcji, więc go nie stosowano. |
| **7. Algorytm ID3: entropia, zysk informacji, model bazowy** | Własne funkcje `calculate_entropy()` i `calculate_information_gain()`, wykres zysków informacyjnych oraz `DecisionTreeClassifier(criterion="entropy")` bez ograniczeń. | Entropia etykiet zbioru treningowego (40:40) wynosi 1 bit. Największy zysk informacyjny ma F13 (0,1704), następnie F16 (0,1298) i F8 (0,1177). Model bazowy ma głębokość 12, 27 liści, accuracy 0,9375 na treningu i 0,7166 na teście. |
| **8. Dobór hiperparametrów** | `GridSearchCV` z `StratifiedKFold` (5 foldów) i `RepeatedStratifiedKFold` (5 foldów × 10 powtórzeń). Przeszukiwano `max_depth`, `min_samples_split` i `min_samples_leaf`, optymalizując `F1 macro`. Dodatkowo mapa wyników i krzywe walidacyjne (`validation_curve`). | Pojedynczy 5-krotny CV wskazał `max_depth=8` (F1 macro 0,6810), ale przy 80 próbkach jest niestabilny, więc wybrano wynik CV powtórzonego: `max_depth=3`, `min_samples_split=25`, `min_samples_leaf=6`, F1 macro 0,7274 (odch. std 0,1075). Krzywe walidacyjne pokazują przeuczenie złożonych drzew. |
| **9. Ewaluacja najlepszego modelu** | Porównanie z modelami odniesienia, accuracy, balanced accuracy, czułość, swoistość, F1, raport klasyfikacji, macierz pomyłek, krzywa precyzja–czułość, ROC AUC oraz eksperyment z podziałem stratyfikowanym 70/30. | Oceniono model na odłożonym zbiorze testowym, osobno dla obu klas, z uwzględnieniem nierównowagi klas. Szczegóły liczbowe podano niżej. |
| **10. Struktura drzewa końcowego i reguły decyzyjne** | `export_text()`, `plot_tree()` oraz `feature_importances_`. | Końcowe drzewo ma głębokość 3 i 5 liści; korzeniem jest F13. Model korzysta tylko z 4 z 22 cech: F13 (0,4790), F11 (0,2453), F16 (0,1439), F7 (0,1318). |
| **11. Wnioski końcowe i ograniczenia** | Podsumowanie wyników. | Model jest umiarkowanie skuteczny i czytelny, ale nie nadaje się do samodzielnej diagnozy (42 ze 172 chorych uznano za zdrowych). |

## Najważniejsze wyniki

### Model bazowy (drzewo bez ograniczeń)

- głębokość drzewa: **12**,
- liczba liści: **27**,
- accuracy na treningu: **0,9375**,
- accuracy na teście: **0,7166**.

### Najlepszy model z wyszukiwania hiperparametrów

- `max_depth = 3`,
- `min_samples_split = 25`,
- `min_samples_leaf = 6`,
- średnie F1 macro w powtórzonej walidacji krzyżowej: **0,7274** (odch. std 0,1075),
- głębokość końcowego drzewa: **3**,
- liczba liści: **5**.

Reguły końcowego drzewa:

```text
|--- F13 <= 0.50
|   |--- F11 <= 0.50
|   |   |--- F7 <= 0.50  -> klasa 0  [29, 5]
|   |   |--- F7 >  0.50  -> klasa 1  [3, 4]
|   |--- F11 >  0.50     -> klasa 1  [3, 8]
|--- F13 >  0.50
|   |--- F16 <= 0.50     -> klasa 1  [5, 12]
|   |--- F16 >  0.50     -> klasa 1  [0, 11]
```

### Wyniki na zbiorze testowym

Porównanie z modelami odniesienia:

| Model | Accuracy | Balanced accuracy | Czułość (klasa 1) | Swoistość (klasa 0) | F1 macro |
|---|---:|---:|---:|---:|---:|
| Zawsze klasa 1 | 0,920 | 0,500 | 1,000 | 0,000 | 0,479 |
| Drzewo bazowe | 0,717 | 0,755 | 0,709 | 0,800 | 0,567 |
| Drzewo po doborze parametrów | 0,759 | 0,778 | 0,756 | 0,800 | 0,600 |

Szczegółowe metryki najlepszego modelu:

| Metryka | Wynik |
|---|---:|
| Accuracy | 0,7594 |
| Balanced accuracy | 0,7779 |
| Precision macro | 0,5998 |
| Recall macro | 0,7779 |
| F1 macro | 0,6001 |
| Precision – klasa 0 (norma) | 0,2222 |
| Recall – klasa 0 (norma, swoistość) | 0,8000 |
| F1 – klasa 0 (norma) | 0,3478 |
| Precision – klasa 1 (wada serca) | 0,9774 |
| Recall – klasa 1 (wada serca, czułość) | 0,7558 |
| F1 – klasa 1 (wada serca) | 0,8525 |
| ROC AUC | 0,766 |
| Average precision | 0,962 |

Macierz pomyłek dała: **TN = 12, FP = 3, FN = 42, TP = 130**. Oznacza to, że 42 przypadki klasy 1 (wada serca) zostały zaklasyfikowane jako klasa 0, co w diagnostyce jest błędem groźniejszym niż 3 fałszywe alarmy.

Wysoka precyzja dla klasy 1 i average precision trzeba czytać z uwzględnieniem tego, że klasa 1 stanowi ok. 92% zbioru testowego. Próg decyzyjny pozostawiono na 0,5, bo nie był dobierany na zbiorze testowym.

### Eksperyment uzupełniający: podział stratyfikowany 70/30

Po połączeniu obu zbiorów (186 rekordów treningowych, 81 testowych) i ponownym doborze parametrów (`max_depth=6`, `min_samples_leaf=6`, `min_samples_split=20`) uzyskano: accuracy **0,852**, balanced accuracy **0,712**, czułość **0,953**, swoistość **0,471**. To pojedynczy podział, w którym powtórzone wzorce mogą trafić do obu części, więc wynik jest orientacyjny.
