# Odkrywanie wad serca z wykorzystaniem drzewa decyzyjnego ID3

Projekt z przedmiotu **Komputerowe Wspomaganie Decyzji**. Celem jest analiza zbioru SPECT Heart i zbudowanie klasyfikatora rozpoznającego etykietę diagnozy na podstawie 22 binarnych cech.

## Dane

W notatniku wykorzystywane są dwa pliki wejściowe:

- `data/SPECT.train` – 80 obserwacji,
- `data/SPECT.test` – 187 obserwacji.

Każdy plik zawiera 23 kolumny: `OVERALL_DIAGNOSIS` (etykieta klasy) oraz cechy `F1`–`F22`. W notatniku przyjęto interpretację `0` jako norma i `1` jako wada serca. Cechy wejściowe mają wartości binarne `0/1`.

**Ważna właściwość danych:** zbiory mają różne proporcje klas. W treningowym znajduje się 40 przypadków klasy 0 i 40 klasy 1, natomiast w testowym 15 przypadków klasy 0 i 172 klasy 1. Ma to znaczenie podczas interpretacji wyników ewaluacji.

## Struktura projektu

```text
spect-hearth/
├── data/
│   ├── SPECT.train
│   └── SPECT.test
├── projekt_id3.ipynb
└── README.md
```

## Przebieg projektu – opis sekcji notatnika

| Sekcja | Co zostało użyte i dlaczego? | Co pokazano? |
|---|---|---|
| **1. Import bibliotek i konfiguracja** | `NumPy`, `pandas`, `matplotlib`, `seaborn` i moduły `scikit-learn`. Ustalono też ziarno losowości, nazwę zmiennej decyzyjnej i listę cech. | Przygotowano środowisko do analizy, wizualizacji, trenowania i oceny modelu. |
| **2. Wczytanie danych** | `pandas.read_csv()` oraz nadanie nazw kolumn. | Wczytano 80 rekordów treningowych i 187 testowych; każdy zbiór ma 22 cechy i jedną etykietę. |
| **3. Kontrola danych** | `info()`, sprawdzanie braków, duplikatów, unikalnych wartości i statystyki opisowe. | W obu zbiorach nie ma brakujących wartości, a dane są binarne. Wykryto 15 duplikatów w treningu i 16 w teście; nie zostały one usunięte. |
| **4. Wartości odstające i nietypowe obserwacje** | Reguła IQR oraz sprawdzenie rekordów, w których wszystkie cechy mają wartość 0. | Zidentyfikowano rzadkie wartości `1` oznaczane przez IQR oraz 14 takich rekordów w treningu i 11 w teście, w których wszystkie cechy są zerowe. Nie usuwano tych obserwacji. |
| **5. Eksploracyjna analiza danych (EDA)** | Wykresy rozkładu klas, udziałów jedynek w cechach, porównanie cech pomiędzy klasami i macierz korelacji. | Pokazano zrównoważenie klas w treningu oraz silną nierównowagę w teście. Zbadano częstość cech i ich zależności; m.in. korelacja F1–F5 wynosi 0,87. |
| **6. Przygotowanie danych do modelowania** | Wydzielenie `X` i `y`, konwersja na typ całkowitoliczbowy oraz ponowna kontrola wartości binarnych. | Przygotowano macierze cech o wymiarach 80×22 i 187×22. Porównano model bez skalowania z `MinMaxScaler` i `StandardScaler`. W tym eksperymencie struktura drzewa, wybierane cechy i predykcje były takie same, a accuracy wynosiło 0,7166. |
| **7. Entropia i zysk informacyjny** | Własne funkcje `calculate_entropy()` i `calculate_information_gain()` oraz wykres zysków informacyjnych. | Entropia zbioru treningowego, przy proporcji klas 40:40, wyniosła 1 bit. Największy zysk informacyjny uzyskała cecha F13 (0,1704), następnie F16 (0,1298) i F8 (0,1177). |
| **8. Model bazowy** | `DecisionTreeClassifier(criterion="entropy")` bez ograniczeń głębokości i wielkości liści. | Model bazowy osiągnął głębokość 12, 27 liści i accuracy 0,9375 na treningu oraz około 0,7166 na teście. |
| **9. Dobór hiperparametrów** | `GridSearchCV`, `StratifiedKFold` i `RepeatedStratifiedKFold`. Przeszukiwano `max_depth`, `min_samples_split` i `min_samples_leaf`, optymalizując `F1 macro`. | Porównano zwykłą 5-krotną walidację z powtórzoną walidacją 5-krotną (10 powtórzeń). Dla powtórzonej walidacji najlepsze były: głębokość 3, `min_samples_split=15`, `min_samples_leaf=6`; średnie F1 macro wyniosło 0,7210 (odchylenie standardowe 0,1143). |
| **10. Ewaluacja najlepszego modelu** | Accuracy, balanced accuracy, precision, recall, F1, raport klasyfikacji i macierz pomyłek. | Oceniono model na odłożonym zbiorze testowym, osobno dla obu klas, z uwzględnieniem nierównowagi klas. Szczegóły liczbowe podano niżej. |
| **11. Struktura drzewa i reguły decyzyjne** | `export_text()` i `plot_tree()`. | Wyświetlono reguły oraz wykres końcowego drzewa. Wybrany model ma głębokość 3 i 6 liści; pierwszym atrybutem podziału jest F13. |
| **12. Ważność cech** | `feature_importances_` z `DecisionTreeClassifier` oraz wykres słupkowy. | W końcowym drzewie największą ważność miała F13 (0,4296), dalej F11 (0,2200), F16 (0,1291), F7 (0,1182) i F8 (0,1031). |

## Najważniejsze wyniki

### Model bazowy

- głębokość drzewa: **12**,
- liczba liści: **27**,
- accuracy na treningu: **0,9375**,
- accuracy na teście: **0,7166**.

### Najlepszy model z wyszukiwania hiperparametrów

- `max_depth = 3`,
- `min_samples_split = 15`,
- `min_samples_leaf = 6`,
- średnie F1 macro w powtórzonej walidacji krzyżowej: **0,7210**,
- głębokość końcowego drzewa: **3**,
- liczba liści: **6**.

Na zbiorze testowym najlepszy model uzyskał:

| Metryka | Wynik |
|---|---:|
| Accuracy | 0,6845 |
| Balanced accuracy | 0,7372 |
| Precision macro | 0,5756 |
| Recall macro | 0,7372 |
| F1 macro | 0,5432 |
| Precision – klasa 1 (wada serca) | 0,9748 |
| Recall – klasa 1 (wada serca) | 0,6744 |
| F1 – klasa 1 (wada serca) | 0,7973 |

Macierz pomyłek dała: **TN = 12, FP = 3, FN = 56, TP = 116**. Oznacza to, że 56 przypadków klasy 1 zostało zaklasyfikowanych jako klasa 0. 