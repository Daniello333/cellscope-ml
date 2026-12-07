# CellScope ML v0.6 — IFN-β: CTRL vs STIM, niezależni dawcy

## Cel

Sprawdzić, czy model trenowany WYŁĄCZNIE na komórkach kontrolnych siedmiu dawców rozpoznaje typy komórek kontrolnych i stymulowanych ósmego dawcy. Eksperyment powtarzamy dla każdego z 8 dawców.

Odróżniamy poprawność techniczną od walidacji biologicznej. Testy syntetyczne nie mówią nic o skuteczności na rzeczywistych PBMC.

## Instalacja Windows / PowerShell

W katalogu rozpakowanej wersji 0.6:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test,h5ad]"
.\.venv\Scripts\python.exe -m pytest -q
```

Nie jest wymagana aktywacja `.venv` (którą PowerShell może blokować).

## Krok 1 — przygotowanie CTRL + STIM z surowego pliku H5AD

Jeżeli poprzednia wersja pobrała dane Kang do sąsiedniego katalogu:

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml kang-prepare --input "..\cellscope-ml-v0.5\data\kang_2018.h5ad" --condition all --max-per-donor 300 --out kang_v06_data
```

Jeśli nie masz tego pliku lub znajduje się gdzie indziej, podaj poprawną ścieżkę albo pobierz dane:

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml kang-prepare --download --condition all --max-per-donor 300 --out kang_v06_data
```

**WAŻNE**: Nie wykorzystuj `kang_prepared.csv` z wersji 0.5 — zawierał tylko `ctrl`. Wersja 0.6 wymaga `ctrl` i `stim`. `--max-per-donor 300` oznacza tutaj 300 komórek **na jednego dawcę i na jeden warunek**, przed QC. Oczekujemy co najwyżej 8 × 2 × 300 = 4800 komórek (po QC może być mniej). Próbkowanie jest losowe w obrębie dawcy i warunku, bez stratyfikacji według typu komórki.

## Krok 2 — eksperyment biologiczny

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml condition-shift --input kang_v06_data\kang_prepared.csv --out kang_v06_shift_results --n-genes 50 --folds 3 --models logistic
```

To 8 zewnętrznych eksperymentów z wewnętrzną walidacją grupową do wyboru hiperparametrów. Pipeline selekcji genów, standaryzacja oraz kalibracja są dopasowywane tylko na CTRL dawców treningowych. W teście danego dawcy wykorzystujemy identyczny model dla jego CTRL i STIM.

### Krótki test działania bez pobierania danych

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml condition-shift --demo --no-calibration --folds 2 --n-genes 12 --out demo_v06_results
```

Dane w `--demo` są **syntetyczne** i służą wyłącznie sprawdzeniu działania kodu.

## Wyniki

| Plik | Znaczenie |
|---|---|
| `metrics.json` | Podsumowanie, średnie po dawcach, opisowy bootstrap różnicy STIM−CTRL |
| `per_donor_condition_metrics.csv` | Macro F1, recall, accuracy, Brier, ECE, coverage: dawca × warunek |
| `paired_donor_differences.csv` | Sparowane różnice STIM−CTRL na poziomie dawcy |
| `per_celltype_recall.csv` | Recall poszczególnych klas w każdej parze dawca × warunek |
| `condition_predictions.csv` | Wszystkie predykcje, rzeczywiste etykiety, stany i pewność |
| `condition_probabilities.csv` | Wektor prawdopodobieństw dla każdej komórki |
| `cv_control_only.csv` | Model i wynik CV wybrany wyłącznie z dawców CTRL |
| `condition_shift_per_donor.png` | Wykres paired macro F1 |
| `exploratory_interferon_markers.csv` | Średnie ekspresje markerów po dawcy i typie komórki; nie jest testem DE |
| `interferon_marker_shift.png` | Różnice ekspresji markerów — opisowo |

## Ważne zastrzeżenia

- Dane ze źródła Kang są z jednego badania; to nie jest test generalizacji między badaniami.
- W podzbiorze przetworzonego źródła, którego używaliśmy, **nie ma genów MT-**. Używaj pola `mitochondrial_genes_in_source` z `manifest.json`; wartość `0` oznacza, że procent mitochondrialnego RNA **nie może być oceniony**. Zero w kolumnie `mito_pct` NIE oznacza braku mitochondrialnego RNA.
- Próbki CTRL i STIM są sparowane na poziomie **dawcy**, nie pojedynczej komórki. Różny skład populacji komórkowych może wpływać na wyniki. Kontroluj też `per_celltype_recall.csv` i liczebności.
- Macro F1 jest liczone dla stałej listy klas występujących w modelu danej iteracji; brakująca klasa dostaje 0, co pozwala wykryć słaby skład próbek, ale bywa konserwatywne.
- Interferonowe markery zostały określone a priori. Analiza ekspresji jest opisowa, nie stanowi dowodu istotności statystycznej ani regulacji przyczynowej.
- Bootstrap 95% dotyczy **różnic między dawcami**, nie poszczególnych komórek. Przy 8 dawcach interpretuj go ostrożnie.
- Model może popełniać błędy z dużą pewnością; klasa `uncertain` nie jest wiarygodnym wykrywaniem nowych typów komórek.

## Co przesłać do oceny

Do dokumentacji eksperymentu zachowaj katalog `kang_v06_shift_results`, `kang_v06_data/manifest.json`, `kang_v06_data/donor_condition_celltype_counts.csv` oraz wynik testów `pytest`. Duży plik `.h5ad` i `kang_prepared.csv` nie są konieczne w archiwum samych wyników.

Źródła: Kang et al. (2018), GEO GSE96583, https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583 ; przetworzony plik AnnData: https://ndownloader.figshare.com/files/34464122
