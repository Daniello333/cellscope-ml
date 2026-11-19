# CellScope ML — opis projektu do portfolio

## Problem
Automatyczna klasyfikacja znanych populacji komórkowych na podstawie danych single-cell RNA-seq oraz rzetelna ocena ograniczeń generalizacji między dawcami i badaniami.

## Implementacja
- Python, scikit-learn, pandas, NumPy, SciPy, Streamlit, Matplotlib, AnnData.
- Pipeline: weryfikacja wejścia → normalizacja CP10K log1p → selekcja genów bez przecieku danych → standaryzacja → regresja logistyczna → predykcje i raport.
- Walidacja z rozdzieleniem dawców; finałowy model ponownie uczony na wszystkich oznaczonych danych po zakończeniu testu holdout.
- Przenośny, bezpieczny format modelu JSON oraz obsługa CSV/H5AD w lokalnym interfejsie.
- Zestaw automatycznych testów i CI dla Windows/Linux, plus dotychczasowe moduły do eksperymentów z interferonem, ablacji genów i open-set detection.

## Wyniki i ograniczenia
- Referencyjny model Kang 2018 (4 klasy, 50 genów) trenowany na 2400 komórkach od 8 dawców. Jednorazowy donor-disjoint holdout: macro F1 ~0,995. To nie jest gwarancja na nowe badania.
- W poprzednim eksperymencie Kang → PBMC3k uzyskano macro F1 ~0,988 dla czterech znanych klas, ale etykiety pochodzą z adnotacji klastrów, a inne typy wyłączono.
- Badano niepewność predykcji oraz open-set detection. Wyniki nie uzasadniają wdrożenia uniwersalnego rozpoznawania nieznanych typów komórek; ten moduł pozostaje eksperymentalny.
- Demonstracyjne dane syntetyczne służą tylko sprawdzeniu działania.

## Możliwe rozszerzenia badawcze
Walidacja na nowym zbiorze z wiarygodnymi adnotacjami, harmonizacja identyfikatorów genów, analiza batch effects i odporność na zmianę typu protokołu scRNA-seq.
