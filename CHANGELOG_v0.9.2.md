# v0.9.2 — Known-only Open-Set Benchmark

- Nowe polecenie: `open-set` (dotychczasowe `unknown-detect` bez zmian).
- Dodana odległość Mahalanobisa z estymatorem Ledoit–Wolf oraz 15-NN w przestrzeni cech dopasowanych na treningu.
- Progi odrzucania wyliczane tylko na out-of-fold odłożonych dawcach Kang.
- Opcjonalne progi osobno dla przewidywanej klasy, z bezpiecznym globalnym fallbackiem.
- Dodatkowa analiza grup pokrewnych typów komórek (wyłącznie na potrzeby raportu; brak trenowanego klasyfikatora hierarchicznego).
- Weryfikacja niezmienności predykcji/progów po zmianie etykiet danych testowych.
- Wszystkie poprzednie polecenia i testy zachowane w projekcie.

**Ograniczenie:** PBMC 3k nie jest świeżym, niezależnym testem — był analizowany w wersjach 0.9 i 0.9.1. Nie można na nim wybierać zwycięzcy i zarazem twierdzić, że metoda została niezależnie zwalidowana.
