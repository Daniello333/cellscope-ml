# CellScope ML v0.7 — porównanie trzech strategii odporności na IFN-β

## Pytanie badawcze

Czy niewielkie pogorszenie klasyfikacji po stymulacji IFN-β (zaobserwowane w wersji 0.6) można ograniczyć przez **(B)** usunięcie z góry zdefiniowanych markerów odpowiedzi interferonowej lub **(C)** uwzględnienie komórek stymulowanych podczas treningu? Porównanie względem **(A)** CTRL-only.

Nie jest to dowód mechanizmu przyczynowego ani niezależna walidacja między badaniami.

| Strategia | Komórki treningowe | Panel cech | Wielkość danych treningowych |
|---|---|---|---|
| A — `ctrl_full` | CTRL od 7 dawców | pełny | punkt odniesienia |
| B — `ctrl_no_ifn` | dokładnie te same CTRL od 7 dawców | bez 8 wcześniej wskazanych genów IFN | identyczna jak A |
| C — `mixed_full` | CTRL i STIM od 7 dawców | pełny | **dopasowana do A/B** osobno dla każdego dawcy i typu komórki |

W każdym z ośmiu zewnętrznych foldów testujemy wszystkie trzy strategie na **tych samych komórkach CTRL i STIM ósmego dawcy**, który nie uczestniczy w żadnym treningu, doborze genów, hiperparametrów ani kalibracji.

Osiem usuwanych markerów: `ISG15`, `IFI6`, `IFIT1`, `IFIT3`, `MX1`, `MX2`, `OAS1`, `STAT1`. Nie są to wszystkie geny reagujące na IFN-β; inne geny interferonowe mogą pozostać w panelu.

**Ważne:** w C próbki STIM pochodzą od *innych* dawców niż badany. To model uwzględniający warunek stymulacji (*domain-exposed*), a nie zero-shot/generalizacja na całkowicie nieznany rodzaj perturbacji.

## Instalacja na Windows (PowerShell)

Rozpakuj archiwum, uruchom PowerShell **w katalogu projektu** i wykonaj:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test,h5ad]"
.\.venv\Scripts\python.exe -m pytest -q
```

Nie musisz aktywować środowiska (`Activate.ps1`), więc blokada wykonywania skryptów nie przeszkadza.

## Krok 1: wykorzystaj przygotowane dane z v0.6

Do analizy potrzebny jest plik `kang_prepared.csv` **z obiema grupami**, utworzony poleceniem `kang-prepare --condition all`. Możesz użyć już istniejącego pliku, nie musisz ponownie ściągać Kang 2018.

Jeżeli katalogi wersji leżą obok siebie, przykładowa ścieżka:

```powershell
..\cellscope-ml-v0.6\kang_v06_data\kang_prepared.csv
```

W przeciwnym razie wskaż pełną lokalizację pliku. Jeśli masz tylko dane kontrolne, wygeneruj je ponownie:

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml kang-prepare --download --condition all --max-per-donor 300 --out kang_v07_data
```

W danych przygotowanych w v0.6 normalizacja opiera się na pełnej liczbie zliczeń UMI w komórce. Plik jest przetworzony, dlatego **nie używaj** flagi `--input-scale counts` (polecenie `robustness` automatycznie traktuje go jako `processed`).

## Krok 2: uruchom prawdziwy eksperyment

Wariant z istniejącym plikiem v0.6:

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml robustness --input "..\cellscope-ml-v0.6\kang_v06_data\kang_prepared.csv" --out kang_v07_results --n-genes 50 --folds 3 --models logistic
```

Wariant z danymi utworzonymi na nowo w v0.7:

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml robustness --input kang_v07_data\kang_prepared.csv --out kang_v07_results --n-genes 50 --folds 3 --models logistic
```

Parametr `--models logistic` zachowuje rodzinę modelu używaną w v0.6. Domyślnie włączona jest sigmoidowa kalibracja prawdopodobieństw wykonywana tylko na foldach treningowych. Nie wybieraj hiperparametrów na podstawie końcowych wyników dawców testowych.

## Krok 3: test techniczny (nie jest analizą Kang)

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml robustness --demo --out v07_demo --n-genes 6 --folds 2 --no-calibration
```

Demo generuje oznaczone **SYNTETYCZNE** komórki. Wynik bliski 1,0 jest oczekiwany i nie świadczy o wartości biologicznej.

## Wyniki do przesłania

Spakuj folder `kang_v07_results` do ZIP i prześlij go do analizy. Istotne pliki:

- `metrics.json` — uśrednione wyniki donor-level + bootstrap donorów dla sparowanych różnic;
- `per_donor_strategy_condition_metrics.csv` — metryki CTRL/STIM każdej strategii, każdego dawcy;
- `paired_strategy_differences.csv` — porównania A/B/C w obrębie tych samych dawców;
- `per_celltype_recall.csv` — czułość limfocytów B, T CD4+, NK, monocytów;
- `fold_audit.csv` — dawcy w treningu, warunki i liczby komórek;
- `strategy_predictions.csv` i `strategy_probabilities.csv` — pełny eksport do weryfikacji;
- `inner_cv_results.csv` — wybór modelu i hiperparametrów;
- `strategy_condition_macro_f1.png` i `strategy_shifts_by_donor.png` — wizualizacje.

**Nie trzeba przesyłać** ciężkiego pliku `.h5ad`, danych osobowych ani oryginalnej macierzy wszystkich genów. Do weryfikacji spójności wyników wystarczy ZIP i, opcjonalnie, wcześniej udostępniony `manifest.json`.

## Jak interpretować efekty

- `stim_gain_vs_ctrl_full > 0` oznacza, że dana strategia osiąga wyższy macro F1 na komórkach STIM niż A dla *tego samego dawcy*.
- `ctrl_gain_vs_ctrl_full < 0` oznacza potencjalny koszt skuteczności dla komórek kontrolnych.
- `shift_stim_minus_ctrl` ocenia odporność modelu na zmianę stanu; wartość bliższa zera nie oznacza automatycznie lepszego klasyfikatora — może wynikać ze spadku wyniku CTRL.
- **Najważniejsze:** sprawdź równocześnie macro F1, recall limfocytów B, accuracy, Brier/ECE i różnice donor-level.
- Przedział bootstrap 95% jest opisowy; losujemy **dawców**, nie pojedyncze komórki. Przy 8 dawcach nie daje to mocnego wnioskowania populacyjnego.

## Ograniczenia

Kang 2018 jest jednym badaniem z adnotacjami uzyskanymi wcześniej. W danych przetworzonych brak genów mitochondrialnych, dlatego nie można zweryfikować mitochondrialnej kontroli jakości. Analizujemy wyłącznie cztery wybrane populacje i markerowy panel genów. W C warunki CTRL/STIM mogą mieć różny skład pojedynczych komórek, choć porównujemy próbki na poziomie dawcy. Usunięcie markerów IFN nie dowodzi przyczynowej roli tych genów w błędach.
