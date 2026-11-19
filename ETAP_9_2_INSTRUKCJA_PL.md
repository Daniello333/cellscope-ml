# CellScope ML v0.9.2 — porównanie detektorów nieznanych komórek

## Cel badawczy

Porównujemy **pięć uprzednio zdefiniowanych** sposobów oceny, czy komórka należy do jednej z czterech znanych klas: limfocyt B, limfocyt T CD4+, monocyt CD14+ lub komórka NK. Poza MSP, entropią i odległością od prototypów dodajemy:

- **Mahalanobis**: najmniejsza regularizowana odległość od centroidu klasy w wybranych i wystandaryzowanych genach. Wspólna macierz kowariancji jest estymowana na resztach po odjęciu średnich klas za pomocą Ledoit–Wolf.
- **kNN**: odległość do 15. najbliższego przykładu z treningu, w tej samej przestrzeni cech.

Większa wartość oznacza bardziej nietypową komórkę. Progi ustalamy **tylko z wyników out-of-fold znanych komórek Kang**, z walidacją rozdzielającą dawców. PBMC 3k pozostaje tylko zbiorem ewaluacyjnym. Nie wolno wybierać „zwycięzcy” na podstawie już wielokrotnie analizowanego PBMC 3k i deklarować, że jest to nowe niezależne potwierdzenie.

## Krok 1 — instalacja i testy

Otwórz PowerShell w folderze rozpakowanego projektu:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test,external]"
.\.venv\Scripts\python.exe -m pytest -q
```

Jeżeli PowerShell blokuje aktywowanie `Activate.ps1`, nie musisz aktywować środowiska. Wszystkie podane komendy wywołują interpreter `.venv` bezpośrednio.

## Krok 2 — ten sam zbiór Kang → PBMC 3k

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml open-set --train "..\cellscope-ml-v0.6\kang_v06_data\kang_prepared.csv" --external "..\cellscope-ml-v0.9\pbmc3k_v09_data\pbmc3k_external.csv" --out pbmc3k_v092_results --n-genes 50 --folds 3 --neighbors 15 --threshold-mode global
```

Zmień ścieżki do lokalizacji Twoich danych. Oryginalny Kang v0.6 zawiera CTRL+STIM; `open-set` domyślnie wybiera **tylko CTRL**.

Opcjonalna analiza progów osobno dla przewidywanych klas, nadal uczonych wyłącznie na Kang:

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml open-set --train "..\cellscope-ml-v0.6\kang_v06_data\kang_prepared.csv" --external "..\cellscope-ml-v0.9\pbmc3k_v09_data\pbmc3k_external.csv" --out pbmc3k_v092_by_class --n-genes 50 --folds 3 --threshold-mode predicted-class
```

**Nie optymalizuj** liczby sąsiadów, progu lub sposobu obliczania odległości na PBMC 3k. Wybór tych parametrów na podstawie wyników testowych zafałszowałby walidację zewnętrzną.

## Pliki wynikowe

- `metrics.json` — wyniki wszystkich pięciu metod, progi, ostrzeżenia metodologiczne.
- `all_cells_predictions.csv` — predykcje i decyzje odrzucenia dla każdej z 2638 komórek.
- `all_cells_probabilities.csv` — prawdopodobieństwa czterech znanych typów.
- `training_oof_scores.csv` — wyniki użyte do wyznaczania progów na Kang.
- `fold_audit.csv` — walidacja rozłączności dawców.
- `rejection_by_cell_type.csv` — odsetki odrzucenia według źródłowej adnotacji.
- `rejection_by_lineage_group.csv` — diagnostyczne grupy blisko spokrewnionych podtypów (CD8+ T i FCGR3A+ Monocytes) i pozostałych klas nieobecnych w treningu.
- `detector_comparison.png` — kompromis między wykryciem nieznanych a zachowaniem znanych.
- `open_set_model.joblib` — model i parametry odrzucania; można **pominąć przy wysyłaniu wyników**.

## Co dalej?

Prześlij folder `pbmc3k_v092_results` spakowany do ZIP wraz z wynikiem testów `pytest`. Przed uznaniem modelu za produkt trzeba przeprowadzić prerejestrowaną ocenę na **kolejnym niezależnym zbiorze**, z ujednoliconymi etykietami i kontrolą pochodzenia danych. Skuteczność czteroklasowej klasyfikacji nie świadczy o możliwości rozpoznania wszystkich nieznanych populacji.
