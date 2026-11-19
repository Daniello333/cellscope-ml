# CellScope ML v1.0 — instrukcja końcowa

## Co dostajesz

Gotowy lokalny interfejs do pracy z pojedynczymi komórkami RNA-seq: trening klasyfikatora, ocenę na odłożonych danych (preferowane rozdzielenie dawców), predykcję nowych komórek, ocenę pewności, eksport modelu jako bezpieczny JSON oraz raport CSV/ZIP. Stare moduły `donor-eval`, `condition-shift`, `robustness`, `ifn-audit`, `external-validate` i `open-set` zachowano jako eksperymenty badawcze.

## Instalacja bez aktywowania PowerShell

W katalogu `cellscope-ml-v1.0`:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[app,test]"
.\.venv\Scripts\python.exe -m pytest -q tests/test_studio.py
.\.venv\Scripts\python.exe -m cellscope_ml.studio_launcher
```

W przeglądarce otwórz `http://127.0.0.1:8501`, jeśli nie otworzy się automatycznie.

## Pierwszy pełny przebieg

1. Zakładka **Trening**: wybierz **Przykład syntetyczny** i **Wytrenuj i przetestuj**.
2. Obejrzyj accuracy, macro F1, liczby dawców w grupach oraz ostrzeżenie dotyczące danych syntetycznych.
3. Pobierz model JSON.
4. Zakładka **Klasyfikacja**: załaduj `examples/demo_query.csv`. Pozostaw tryb przetworzony `log1p(CP10K)` i próg 0,65.
5. Kliknij **Klasyfikuj**, sprawdź predykcje, pobierz `cellscope_report.zip`.

## Własne dane

- Podaj adnotowaną macierz `.csv` lub `.h5ad`; dla pliku CSV wymagana jest numeryczna macierz ekspresji genów. Opcjonalne `cell_type`, `donor`, `cell_id`. Jeżeli masz identyfikatory dawców, koniecznie z nich korzystaj podczas treningu.
- Użyj normalizacji dokładnie takiej jak dla modelu: `log1p(10000 × counts / all-gene total)`.
- Dla zliczeń z `.h5ad` aplikacja liczy sumy z całej `.X`; jeśli `.X` już zawiera dane przetworzone, wybierz tryb **Przetworzone**.
- CSV z samym panelem genów w trybie raw counts wymaga kolumny `total_counts` wyznaczonej z całego transkryptomu.
- Nie używaj tego narzędzia do decyzji klinicznych.

## Co zostało zweryfikowane, a co nie

- Testy jednostkowe potwierdzają przenośność modelu, nieprzeciekanie między dawcami w odłożonym podziale, odporność na zmianę kolejności genów i odrzucanie niekompletnych wejść.
- Żadne narzędzie nie potwierdzi biologicznej tożsamości komórki bez odpowiedniego eksperymentu referencyjnego.
- Flaga `uncertain` jest obliczana z maksymalnego prawdopodobieństwa **niekalibrowanej** regresji logistycznej. Nie jest to zwalidowane rozpoznawanie nowego typu komórki.
- Zaawansowane metody open-set z poprzednich wersji (w tym Mahalanobis i kNN) pozostają badawcze; obecna aplikacja celowo nie przedstawia ich jako zwalidowanych metod.
- Do wdrożenia na niezależnych kohortach potrzebne są nowe zbiory z wiarygodnymi adnotacjami, standardowa kontrola jakości, niezależna walidacja oraz testy obciążeniowe dla większych plików.

## Następne kroki publikacyjne i portfolio

Dodaj własny link do repozytorium GitHub, zrzuty ekranu uruchomionego interfejsu i opis ograniczeń. Jeżeli projekt ma stanowić pracę naukową, dodaj niezależny eksperyment z predefiniowanym protokołem i opis źródeł adnotacji. Nie traktuj wyników PBMC 3k (używanych wielokrotnie w rozwoju algorytmu) jako nowego, nieanalizowanego wcześniej testu końcowego.

## Dołączony model referencyjny Kang 2018

W zakładce **Klasyfikacja** można wybrać model referencyjny Kang, bez ponownego treningu. To 4-klasowy model eksperymentalny dla `B cells`, `CD14+ Monocytes`, `CD4 T cells`, `NK cells`; wykorzystuje 50 wybranych genów z 145-genowego panelu. Jego metryki kontrolne z pojedynczego donor-disjoint holdout (600 komórek od dwóch dawców) to accuracy 0,995 i macro F1 około 0,9947. Model końcowy refitowano na 2400 komórkach. Te wyniki nie stanowią gwarancji dokładności na innych zbiorach ani potwierdzonego rozpoznania nowych typów komórek.
