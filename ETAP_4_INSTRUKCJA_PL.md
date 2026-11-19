# Etap 4 — walidacja między niezależnymi dawcami

## Cel biologiczny

Nie wystarczy uzyskać wysokiego F1 po losowym podziale komórek. Komórki jednego dawcy mogą być do siebie podobne z powodów biologicznych i technicznych. Dlatego testujemy model kolejno na całych dawcach, którzy nie uczestniczyli w treningu ani w walidacji parametrów.

### Co różni eksperyment od v0.3?

1. W v0.3 wykonywaliśmy jeden podział na część treningową i testową.
2. W v0.4 tworzymy tyle testów, ilu jest dawców: w każdym jeden dawca jest **całkowicie niewidoczny** dla procesu trenowania.
3. Selekcja genów, tuning oraz opcjonalna kalibracja są przeprowadzane wyłącznie na pozostałych dawcach, z wewnętrznymi rozdzielnymi grupowo podziałami.
4. Po testach otrzymujemy tabelę różnic między dawcami; pojedynczy wskaźnik liczony po wszystkich komórkach mógłby ukrywać szczególnie trudnych dawców.

## Instalacja i pierwsze wykonanie (Windows PowerShell)

Otwórz PowerShell w rozpakowanym folderze `cellscope-ml-v0.4`:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test,h5ad]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m cellscope_ml donor-eval --demo --out donor_v04_results
```

Nie musisz zmieniać `ExecutionPolicy`, ponieważ odwołujemy się bezpośrednio do `python.exe`.

Eksperyment demonstracyjny wykorzystuje **sztuczne profile ekspresji** (6 symulowanych dawców × 3 typy komórek × 40 komórek = 720). Wysoki F1 na tych danych nie potwierdza działania na biologicznych danych scRNA-seq.

## Jak uruchomić na prawdziwych danych?

Gdy masz dane `.h5ad` z informacją o rzeczywistym dawcy w `.obs`:

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml donor-eval --input "D:\Bioinformatics\multidonor.h5ad" --label cell_type --group donor --input-scale processed --models logistic forest --out donor_real_results
```

Jeżeli plik ma inne nazwy kolumn, zmień `--label` i `--group`. Warunek: `--group` musi być identyfikatorem autentycznego dawcy (nie sztucznym numerem grupy).

Jeśli nie masz takiego zbioru, **nie dodawaj losowo kolumny `donor` do PBMC68k reduced** — nie stworzy to niezależnych próbek.

## Co przesłać do weryfikacji?

Spakuj cały `donor_v04_results` do ZIP. Najistotniejsze pliki:

- `metrics.json`
- `per_donor_metrics.csv`
- `donor_predictions.csv`
- `per_donor_model_comparison.csv`
- `donor_celltype_counts.csv`
- `donor_macro_f1.png` i `donor_coverage.png`
- wynik polecenia `python -m pytest -q` (może być tekst lub zrzut ekranu)

## Czego będziemy szukać?

- Czy każdy dawca pojawia się **raz** w testach?
- Czy model wybiera hiperparametry tylko na dawcach treningowych?
- Czy niektóre komórki mają typ niewystarczająco reprezentowany w treningu?
- Jak bardzo różnią się F1 i odsetki odrzuceń między dawcami?
- Czy zwiększony próg pewności pozostawia odpowiednią liczbę predykcji?
- Czy efekty partii, skład komórkowy lub nietypowe warunki biologiczne mogą tłumaczyć trudniejsze próbki?

**Ograniczenie naukowe:** ocena na 6 syntetycznych dawcach to test poprawności kodu. Walidacja biologiczna wymaga danych z niezależnych próbek oraz uważnego sprawdzenia pochodzenia etykiet i preprocessingu.
