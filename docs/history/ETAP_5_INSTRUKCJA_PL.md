# Etap 5. Pierwsza walidacja Leave-One-Donor-Out na prawdziwych komórkach (Kang 2018)

## Wymagania

- Windows i Python 3.10–3.13 (64-bit), połączenie z internetem **tylko do pobrania danych i pakietów**.
- Miejsce na dysku: orientacyjnie 1–2 GB na dane i środowisko. Publicznego zbioru **nie dołączamy** do ZIP.
- Powstały projekt ma charakter naukowo-edukacyjny, a nie diagnostyczny.

## 1. Instalacja (PowerShell bez aktywowania .venv)

Przejdź do katalogu `cellscope-ml-v0.5`:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[h5ad,test]"
.\.venv\Scripts\python.exe -m pytest -q tests/test_kang.py
```

Ostatnie polecenie powinno zwrócić **6 passed** (nowe testy). Cały zestaw jest cięższy obliczeniowo:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## 2. Pobieranie i przygotowanie zbioru Kang (2018)

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml kang-prepare --download --input data/kang_2018.h5ad --condition ctrl --max-per-donor 300 --out kang_v05_data
```

Program automatycznie pobierze przetworzony zbiór Kang z publicznego mirrora Figshare, o ile nie ma go w folderze `data`. Link źródłowy:
https://ndownloader.figshare.com/files/34464122

Jeśli automatyczne pobieranie nie powiedzie się (np. blokada sieci), pobierz plik ręcznie pod powyższym adresem jako `data/kang_2018.h5ad`, a następnie wykonaj polecenie **bez** `--download`:

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml kang-prepare --input data/kang_2018.h5ad --condition ctrl --max-per-donor 300 --out kang_v05_data
```

Wszystkie operacje czytania dużego H5AD odbywają się partiami. Program wybiera **losowe komórki w obrębie każdego dawcy** spośród czterech zadanych populacji, a następnie wykonuje QC dla wybranych komórek. Nie równoważy liczebności klas na podstawie etykiet testowych.

Źródło jest wstępnie przetworzone i adnotowane. Jeśli dane w `.X` okażą się **już znormalizowane**, narzędzie **odmówi** traktowania ich jak surowych zliczeń; można wskazać surową warstwę `--layer counts`, jeżeli istnieje. Nie używaj `--input-scale counts` dla wynikowego CSV — program normalizuje dane w kroku przygotowania.

### Pliki `kang_v05_data/`

- `kang_prepared.csv` — macierz log1p z ustalonym panelem genów, nazwy komórek, rzeczywiste identyfikatory dawców i typy komórek.
- `qc_per_cell.csv` — kontrola jakości na podstawie oryginalnej pełnej macierzy zliczeń (odczytane geny, UMI, frakcja mitochondrialna).
- `donor_condition_celltype_counts.csv` — liczebności czterech populacji wśród dawców.
- `manifest.json` — manifest źródła, doboru próby, filtracji i normalizacji.

**Ważne ograniczenie:** lista markerów biologicznych jest z góry zadana. Nie została wybrana na podstawie danych testowych, ale ogranicza to problem do benchmarku z wiedzą dziedzinową, a nie odkrywania markerów de novo. Liczebności klas są naturalnie nierównomierne, a odłożone próbki pochodzą wciąż z jednego badania.

## 3. Walidacja między dawcami — właściwy eksperyment

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml donor-eval --input kang_v05_data/kang_prepared.csv --label cell_type --group donor --input-scale processed --models logistic --n-genes 50 --folds 3 --threshold 0.65 --out kang_v05_results
```

Regresja logistyczna, wybór 25/50 genów i kalibracja działają **wewnątrz każdego zewnętrznego podziału według dawców**. W tym benchmarku `donor-eval` powinno wykonać po jednym eksperymencie z każdym dawcą jako odłożonym testem. Wewnętrzne CV, selekcja genów, standaryzacja i kalibracja korzystają wyłącznie z pozostałych dawców.

Jeżeli eksperyment będzie długo trwał, możesz na początek skrócić go przy przygotowaniu danych, np. `--max-per-donor 150`. To zmieni wielkość próby, więc dokumentuj ustawienia i **nie porównuj metryk z eksperymentami o innej próbce, jakby to był identyczny test**.

## 4. Kontrola spójności wyników

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml kang-audit --input kang_v05_data/kang_prepared.csv --results kang_v05_results --out kang_v05_audit
```

Kontrola wymaga, aby każda komórka miała dokładnie jedną predykcję, a etykieta i dawca testowy odpowiadały oryginalnym metadanym. Tworzy wyniki dla każdej kombinacji dawca–typ komórki i dla dawców w poszczególnych warunkach eksperymentu.

## 5. Archiwizacja wyników

Zachowaj w archiwum wynikowym:

- `kang_v05_data/manifest.json`
- `kang_v05_data/donor_condition_celltype_counts.csv`
- `kang_v05_results/metrics.json`
- `kang_v05_results/per_donor_metrics.csv`
- `kang_v05_results/donor_predictions.csv`
- `kang_v05_results/per_donor_model_comparison.csv`
- `kang_v05_audit/audit.json`
- `kang_v05_audit/per_donor_celltype_recall.csv`
- rezultat `pytest` jako tekst lub zrzut terminala.

Nie musisz wysyłać dużego oryginalnego `kang_2018.h5ad`, ani pełnego `kang_prepared.csv` (ten ostatni tylko gdy pojawią się problemy).

## Jak interpretować wyniki?

- Raportuj osobno *mean donor macro F1* i każdy F1 dawcy, nie tylko pooled accuracy. Komórki pojedynczego dawcy są powiązane.
- `ctrl` jest tylko pierwszym eksperymentem. Następne etapy: `stim` i `all` oraz osobne analizy wpływu warunku eksperymentalnego; ich metryki nie są bezpośrednio porównywalne ze względu na zmienioną próbę.
- Wybór wyłącznie czterech **znanych** populacji za pomocą ich prawdziwych etykiet tworzy *closed-set task*. Program w tej konfiguracji nie potrafi rozpoznawać piątej, nieznanej populacji.
- Przygotowanie korzysta z wcześniej opublikowanych adnotacji i markerów, ale nie z globalnej nadzorowanej selekcji cech według typów komórek. Warto oddzielić wpływ samych adnotacji źródłowych od działania modelu.
- Nawet dobre wyniki na nowych dawcach **z tego samego badania** nie są walidacją na niezależnym zewnętrznym badaniu.

## Źródła danych

- Kang et al., *Multiplexed droplet single-cell RNA-sequencing using natural genetic variation*, Nature Biotechnology (2018), DOI: 10.1038/nbt.4042.
- GEO GSE96583: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583
- Przetworzony AnnData (figshare, wykorzystywany w ekosystemie pertpy/scverse): https://ndownloader.figshare.com/files/34464122
- Sposób doboru dawców i przetworzonego zbioru: https://pylimma.readthedocs.io/en/latest/tutorials/kang_pbmc.html
