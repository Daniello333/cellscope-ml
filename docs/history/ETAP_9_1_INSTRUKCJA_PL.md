# CellScope ML v0.9.1 — wykrywanie nieznanych typów komórek

## Co zmieniło się w stosunku do v0.9?

**v0.9** obliczał skuteczność na czterech znanych typach PBMC3k i nie obejmował pozostałych typów komórek. **v0.9.1** klasyfikuje **wszystkie** komórki, a następnie może zastąpić przewidywaną etykietę napisem `Unknown`, gdy wynik oceny nowości przekracza próg.

Tryb `unknown-detect` porównuje trzy rozwiązania:

- `msp` — wynik nowości `1 - max(prawdopodobieństwo klasy)`.
- `entropy` — znormalizowana entropia prawdopodobieństw czterech klas.
- `prototype_distance` — odległość od najbliższego centroidu klasy w przestrzeni **wybranych i wystandaryzowanych na treningu** genów.

Dla każdego rozwiązania ustalamy próg z rozkładu wyników na **znanych komórkach Kang** przewidzianych out-of-fold w walidacji dzielącej całych dawców. Domyślny parametr `--known-retention 0.95` oznacza próbę zachowania ok. 95% znanych komórek w walidacji **Kang**, a **nie obietnicę** zachowania ich w PBMC3k. Progi ani hiperparametry nie są dostrajane z wykorzystaniem etykiet PBMC3k.

## Instalacja i testy (Windows PowerShell)

W katalogu rozpakowanego `cellscope-ml-v0.9.1` wykonaj:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test,external]"
.\.venv\Scripts\python.exe -m pytest -q
```

Oczekiwane: `52 passed` (testy w Linux; sprawdź osobno na Windows).

## Uruchomienie na Twoich danych

Użyj pliku `kang_prepared.csv` przygotowanego w wersji v0.6 i pliku `pbmc3k_external.csv` z v0.9. **Nie trzeba ponownie pobierać danych.**

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml unknown-detect --train "..\cellscope-ml-v0.6\kang_v06_data\kang_prepared.csv" --external "..\cellscope-ml-v0.9\pbmc3k_v09_data\pbmc3k_external.csv" --out pbmc3k_v091_unknown_results --n-genes 50 --folds 3 --known-retention 0.95
```

Dostosuj ścieżki do faktycznej lokalizacji plików. Zwykła zmiana nazw folderów nie wpływa na wyniki, ale inne próbkowanie komórek Kang może zmienić metryki.

## Najważniejsze wyniki

- `metrics.json` — wyniki trzech detektorów, dokładne progi, liczności klas, AUROC i average precision dla detekcji nieznanych komórek.
- `all_cells_predictions.csv` — pełne predykcje, trzy oceny nowości i informacja, czy wynik został odrzucony.
- `all_cells_probabilities.csv` — prawdopodobieństwa czterech typów dla **wszystkich** komórek.
- `rejection_by_cell_type.csv` — odsetek odrzuceń dla każdej adnotowanej populacji, także nieznanej.
- `training_oof_scores.csv` — wyniki nowości na znanych komórkach Kang z walidacji wyłączającej dawców.
- `fold_audit.csv` — dawcy z treningu i walidacji dla każdego podziału.
- `rejection_rates_by_type.png` — wykres wyników.
- `selected_training_genes.csv` — wybrane geny modelu końcowego.
- `unknown_detector.joblib` — zamrożony model i progi. **Nie otwieraj plików joblib z niezaufanych źródeł.**

`truth_for_evaluation_only` to referencyjna adnotacja PBMC3k do obliczenia metryk **po predykcji**. Nie jest używana do treningu ani do ustawienia progów.

## Dlaczego to trudne?

Komórki CD8 T mogą mieć bardzo podobną ekspresję genów do CD4 T, a monocyty FCGR3A+ do CD14+. Model zamknięty na cztery klasy może przypisać im wysokie prawdopodobieństwo jednej ze znanych klas, chociaż nie są częścią jego ontologii treningowej.

Wykrywanie „Unknown” nie dowodzi odkrycia nowego biologicznie typu komórki. Oznacza jedynie, że na podstawie wybranego detektora profil jest słabo zgodny z referencją treningową. Przesunięcie technologiczne pomiędzy badaniami też może podnieść wynik nowości.

## Ograniczenia metodologiczne

- PBMC3k analizowaliśmy już w wersji v0.9. Zatem wyniki v0.9.1 są **eksploracyjne**, a nie nową, niezależną walidacją potwierdzającą.
- Etykiety PBMC3k pochodzą z interpretacji klastrów ekspresji, nie z niezależnego pomiaru referencyjnego.
- Model i progi opierają się na jednym badaniu treningowym; 95% pokrycia z Kang nie musi przenosić się na PBMC3k.
- Analiza znanych klas i „Unknown” pozostaje oceną klas z narzuconego wcześniej zestawu; obecność rzadkich lub przejściowych stanów może obniżyć jakość.
- Wyboru najlepszego detektora **nie należy** teraz dostrajać pod PBMC3k bez osobnego, nowego zbioru walidacyjnego.

## Co przesłać do kontroli?

Do dokumentacji wyników wystarczy katalog `pbmc3k_v091_unknown_results` (bez `unknown_detector.joblib`) oraz wynik `pytest`. Porównywane wskaźniki obejmują odsetek poprawnych odrzuceń, fałszywe odrzucenia znanych typów, AUROC/AUPRC i dokładność zaakceptowanych predykcji.
