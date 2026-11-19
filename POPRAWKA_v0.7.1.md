# CellScope ML v0.7.1 — poprawka precyzji prawdopodobieństw

Problem zgłoszony na Windows: `tests/test_robustness.py::test_three_strategies_and_strict_donor_disjointness` sporadycznie nie przechodził przez sumy prawdopodobieństw różniące się od 1 o ok. 1.23e-7. Nie był to dowód niepoprawności klasyfikatora.

## Co zmieniono

- W `src/cellscope_ml/robustness.py` dodano `_normalize_probabilities`, która konwertuje wyjście `predict_proba` na `float64`, weryfikuje wartości i normalizuje każdy wiersz przed dalszym przetwarzaniem oraz zapisem.
- Nie poluzowano asercji istniejącego testu.
- Dodano niezależny test regresyjny obejmujący `float32` oraz eksport i odczyt pliku CSV.
- Uaktualniono numer pakietu do `0.7.1`.

## Uruchomienie w PowerShell

Rozpakuj nowe archiwum, uruchom PowerShell w folderze `cellscope-ml-v0.7.1`, a następnie:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test,h5ad]"
.\.venv\Scripts\python.exe -m pytest -q
```

Oczekiwany wynik: `38 passed`.

Do eksperymentu na Kang 2018:

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml robustness --input "..\cellscope-ml-v0.6\kang_v06_data\kang_prepared.csv" --out kang_v071_results --n-genes 50 --folds 3 --models logistic
```

Podmień ścieżkę wejścia, jeśli plik `kang_prepared.csv` leży w innym miejscu.

## Uwagi

Testy uruchomiono lokalnie w środowisku Linux (38/38). Test Windows wymaga uruchomienia na Twoim komputerze; różnice wersji NumPy/scikit-learn mogą nadal ujawnić osobne problemy.
