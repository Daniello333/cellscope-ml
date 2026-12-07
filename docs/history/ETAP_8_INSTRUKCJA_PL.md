# Etap 8 — dlaczego usunięcie genów IFN nie zmieniło klasyfikacji?

## Cel eksperymentu

W wersji v0.7.1 modele A (`ctrl_full`) i B (`ctrl_no_ifn`) wygenerowały identyczne predykcje i prawdopodobieństwa. Nie dowodzi to, że interferon nie wpływa na ekspresję. Model A mógł po prostu nie wybrać usuwanych markerów spośród 50 genów używanych przez klasyfikator.

Wersja v0.8 umożliwia weryfikację tej hipotezy i zbadanie wymuszonej obecności markerów IFN.

## Instalacja (PowerShell w rozpakowanym katalogu v0.8)

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test,h5ad]"
.\.venv\Scripts\python.exe -m pytest -q
```

W środowisku testowym przeszły 44 testy. Po instalacji na Windows sprawdź własny wynik.

## Eksperyment 1 — wykaz wybranych genów dla A/B/C

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml robustness --input "..\cellscope-ml-v0.6\kang_v06_data\kang_prepared.csv" --out kang_v08_features --n-genes 50 --folds 3 --models logistic
```

Otwórz kolejno:

1. `ifn_selection_and_equivalence_audit.csv` — czy A w ogóle wybrał geny IFN? Czy wybrane geny A/B są takie same? Czy ich prawdopodobieństwa różnią się?
2. `gene_selection_stability.png` i `gene_selection_stability.csv` — geny wybierane przez wiele podziałów treningowych.
3. `logistic_coefficients_by_heldout_donor.csv` — współczynniki klasyfikatora dla poszczególnych klas. **Nie są** współczynnikami zespołu kalibracyjnego.

Jeśli w A nie wybrano żadnego genu IFN, identyczność A i B ma proste wyjaśnienie programistyczne. W przeciwnym razie należy zbadać, dlaczego mimo zmiany cech predykcje nie uległy zmianie.

## Eksperyment 2 — kontrolowana ablacja

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml ifn-audit --input "..\cellscope-ml-v0.6\kang_v06_data\kang_prepared.csv" --out kang_v08_ifn --n-genes 50 --folds 3
```

`excluded_ifn`: 50 genów spoza ośmiu wybranych markerów IFN.

`forced_ifn`: 8 markerów IFN + 42 wybrane geny spoza grupy IFN.

Oba warianty są trenowane tylko na CTRL siedmiu dawców i testowane na CTRL/STIM ósmego. Każda część procesu nadzorowanego działa wyłącznie na dawcy treningowym / foldach treningowych.

Analizuj: `metrics.json`, `paired_donor_differences.csv`, `fold_audit.csv`, `selected_genes_by_heldout_donor.csv` oraz `ifn_ablation_per_donor.png`.

**Ograniczenie:** równa liczba cech to jeszcze nie izolowany eksperyment przyczynowy. W wariancie wymuszonym część genów innych niż IFN musi zostać zastąpiona genami IFN. Wynik mierzy efekt konstrukcji panelu, nie biologicznego knock-outu.

## Jeśli nie masz pliku kang_prepared.csv

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml kang-prepare --download --condition all --max-per-donor 300 --out kang_v08_data
```

Następnie użyj `--input kang_v08_data\kang_prepared.csv` w obu poleceniach. Pobieranie wymaga dostępu do Internetu.

## Jakie pliki prześlesz?

Do archiwum wyników należą katalogi `kang_v08_features` i `kang_v08_ifn` oraz raport z `pytest`. Duże wejściowe pliki `.h5ad` i `kang_prepared.csv` nie są niezbędne w tym eksporcie.

## Co jest potwierdzone na tym etapie?

**Kontrola techniczna wersji v0.8:** moduły uruchomiono na danych syntetycznych; w tamtym zestawie testowym odnotowano 44 zaliczone testy.

**Ograniczenie biologiczne:** wpływ wymuszonego panelu IFN na rzeczywiste komórki Kang wymaga odrębnej ewaluacji na danych biologicznych.

Kolejny ważny etap po analizie: inny zbiór scRNA-seq, najlepiej od innego zespołu badawczego, z niezależnymi etykietami typów komórek i dawcy.
