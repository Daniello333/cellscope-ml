# CellScope ML — analiza i klasyfikacja danych scRNA-seq

Projekt obejmuje aplikację w Pythonie do uczenia klasyfikatora typów komórek na danych single-cell RNA-seq oraz oceny jego działania na komórkach od dawców niewykorzystanych w treningu.

## Implementacja

- Obsługa macierzy ekspresji w formatach CSV i H5AD, z kontrolą normalizacji.
- Selekcja genów i standaryzacja dopasowywane tylko na zbiorze treningowym.
- Regresja logistyczna z oceną donor-disjoint holdout, gdy dostępne są identyfikatory dawców.
- Lokalny interfejs Streamlit, interfejs wiersza poleceń, eksport modelu JSON i raportów.
- Testy automatyczne uruchamiane w środowiskach Windows i Linux.

## Wyniki

Model referencyjny na danych Kang 2018 obejmuje cztery klasy komórek układu odpornościowego. W pojedynczym teście z rozdzieleniem dawców (600 komórek od dwóch dawców) uzyskano **accuracy 0,995** i **macro F1 0,9947**. Model końcowy wytrenowano ponownie z wykorzystaniem wszystkich 2400 komórek.

W części badawczej przeanalizowano również wpływ stymulacji interferonem, zmianę rozkładu danych między dawcami oraz metody oznaczania predykcji jako niepewnych.

## Zakres interpretacji

Wyniki odnoszą się do określonego zestawu danych i znanych klas. Nie stanowią niezależnej walidacji na innych kohortach. Funkcja `uncertain` korzysta z progu prawdopodobieństwa i nie zapewnia rozpoznawania nieznanych typów komórek. Przykłady syntetyczne służą do testowania działania programu.

**Repozytorium i uruchomienie:** [CellScope ML](README.md)
