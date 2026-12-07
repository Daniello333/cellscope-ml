# CellScope ML v0.9 — walidacja zewnętrzna na PBMC 3k

## Co nowego?

**Zmiana techniczna (v0.8.1):** `NonconstantKBest` usuwa geny o zerowej wariancji **wewnątrz każdego folda treningowego**, zanim wykona ANOVA. Nazwy cech po selekcji zachowują poprawne indeksy. Jeżeli po filtrowaniu zostaje mniej niż wskazane `k`, program zgłasza błąd zamiast po cichu obniżać rozmiar panelu.

**Eksperyment v0.9:** model trenujemy na danych Kang 2018 (ośmiu dawców, tylko CTRL), a następnie **bez douczania na PBMC 3k** badamy klasyfikację czterech wspólnych typów komórek. Wewnętrzna walidacja grupuje komórki według dawców. W zewnętrznej macierzy uwzględniamy surowe zliczenia UMI i dokonujemy per-cell normalizacji względem sumy zliczeń **wszystkich genów**; etykiety pobieramy z adnotowanej wersji PBMC 3k i łączymy po barcode. Wcześniej przeskalowanego `.X` z `pbmc3k_processed` **nie traktujemy jak surowych zliczeń**.

## Uruchomienie na Windows 10/11 w PowerShell

1. Rozpakuj projekt i otwórz PowerShell w katalogu `cellscope-ml-v0.9`.
2. Utwórz środowisko i zainstaluj zależności:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test,external]"
.\.venv\Scripts\python.exe -m pytest -q
```

Oczekiwany rezultat w środowisku testowym: **48 passed**.

3. Pobierz i przygotuj *zewnętrzny* zbiór PBMC 3k (pierwsze uruchomienie wymaga internetu):

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml external-pbmc3k-prepare --out pbmc3k_v09_data
```

Scanpy może pobrać dwie wersje danych i przechowywać je w cache. Jeśli masz obie wersje `.h5ad` lokalnie, użyj `--raw-h5ad sciezka\raw.h5ad --labels-h5ad sciezka\processed.h5ad` zamiast automatycznego pobrania. **Uwaga:** raw.h5ad musi zawierać surowe zliczenia PBMC3k; processed.h5ad jedynie barcodes i adnotacje `louvain` odpowiadające temu samemu eksperymentowi.

4. Przeprowadź eksperyment, podając prawdziwy plik `kang_prepared.csv` z wersji 0.6:

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml external-validate --train "..\cellscope-ml-v0.6\kang_v06_data\kang_prepared.csv" --external "pbmc3k_v09_data\pbmc3k_external.csv" --out pbmc3k_v09_results --train-condition ctrl --n-genes 50 --folds 3
```

Jeśli dane `kang_prepared.csv` masz w innym folderze, zmień jedynie ścieżkę po `--train`. Wersja 0.9 nie wymaga ponownego pobrania Kang 2018.

## Co powstanie?

`pbmc3k_v09_data/`: `pbmc3k_external.csv`, `external_manifest.json`.

`pbmc3k_v09_results/`: `metrics.json`, `external_predictions.csv`, `external_probabilities.csv`, `confusion_matrix.csv`, `external_confusion_matrix.png`, `class_report.csv`, `selected_training_genes.csv`, `threshold_coverage.csv`, `model.joblib`.

**Dokumentacja wyników:** katalog `pbmc3k_v09_results` (bez konieczności dołączania `model.joblib`) oraz `external_manifest.json`. Dla odtwarzalności należy też zachować wersje bibliotek i użyte polecenia CLI.

## Krytyczne ograniczenia naukowe

- To **pierwsza, eksploracyjna walidacja między badaniami**, nie diagnoza kliniczna ani pełna identyfikacja typów komórek.
- `pbmc3k_processed.obs["louvain"]` to **adnotacje klastrów na podstawie ekspresji**, nie niezależne potwierdzenie typu komórki. Zwracamy uwagę na rozbieżności etykiet i różne protokoły akwizycji.
- Oceniamy tylko cztery klasy wspólne z Kang (`B cells`, `CD4 T cells`, `CD14+ Monocytes`, `NK cells`); inne typy są **wyłączone z metryk**, nie klasyfikowane jako „unknown”.
- Nie stosujemy PCA, HVG, skalowania globalnego ani doboru cech na danych PBMC 3k. Lista wspólnych genów jest ustalana wyłącznie na podstawie dostępności nazw genów w dwóch zbiorach, a etykiety PBMC3k służą tylko do oceny po zakończonym treningu.
- Jeżeli panel zewnętrzny ma mniej niż 80% genów treningowych lub mniej niż `--n-genes`, **program kończy działanie błędem**. Braków nie uzupełniamy zerami.
- Prawdopodobieństwa modelu v0.9 **nie są kalibrowane**; ECE/Brier traktujemy wyłącznie opisowo. Nie dopasowuj progów na wynikach z PBMC3k, jeśli te same komórki mają pozostać niezależnym testem.
- Podczas dopasowania modelu na całym Kang do PBMC3k nie ma już niezależnego zbioru testowego Kang — korzystamy z wcześniejszej walidacji między dawcami jako źródła oceny wewnętrznej.

## Źródła

- Scanpy — `scanpy.datasets.pbmc3k()` (raw 10x PBMC3k): https://scanpy.readthedocs.io/en/stable/generated/scanpy.datasets.pbmc3k.html
- Scanpy — `scanpy.datasets.pbmc3k_processed()`: https://scanpy.readthedocs.io/en/stable/generated/scanpy.datasets.pbmc3k_processed.html
- Kang et al. 2018 (GSE96583): https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583
