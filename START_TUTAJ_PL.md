# Aktualizacja v0.9.2

Nowy etap znajduje się w `ETAP_9_2_INSTRUKCJA_PL.md`.

# CellScope ML v0.9.1 — START TUTAJ

Najpierw przeczytaj **ETAP_9_1_INSTRUKCJA_PL.md**. Zawiera polecenia Windows i opis oceny nieznanych komórek. Poprzednie etapy działają tak samo jak w v0.9.

W PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test,external]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m cellscope_ml unknown-detect --train "..\cellscope-ml-v0.6\kang_v06_data\kang_prepared.csv" --external "..\cellscope-ml-v0.9\pbmc3k_v09_data\pbmc3k_external.csv" --out pbmc3k_v091_unknown_results --n-genes 50 --folds 3
```

Testy: `52 passed` w środowisku Linux. Oczekiwany licznik na Windows: 52.

**Uwaga:** próg jest dobierany z danych Kang, a PBMC3k to eksploracyjny test na wcześniej analizowanym zbiorze. Nie nazywaj tego produkcyjnym narzędziem do wykrywania nowych typów komórek.
