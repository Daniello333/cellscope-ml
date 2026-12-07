# Changelog v0.9.1

- Dodano `unknown-detect` — znane/nieznane typy komórek, 3 detektory (`msp`, `entropy`, `prototype_distance`).
- Każdy próg wyznaczany wyłącznie na znanych komórkach Kang na podstawie wyników out-of-fold, z rozdzieleniem dawców.
- Uzupełniono raporty o `unknown_rejection_recall`, `unknown_false_accept_rate`, `known_retention`, `unknown_auroc` i `unknown_average_precision`.
- Wszystkie komórki PBMC3k oceniane, bez wyłączania z predykcji pozostałych klas.
- Zachowano wszystkie komendy i testy v0.9; dodano 4 testy (łącznie 52/52).
- Zaznaczono jawnie, że PBMC3k było już wcześniej analizowane i nie jest nowym niezależnym potwierdzeniem skuteczności.
