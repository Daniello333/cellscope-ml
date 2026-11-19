# v0.9.0 — External Validation

- Dodano `NonconstantKBest`: fold-local zero-variance filtering oraz zachowane indeksy oryginalnych genów.
- Wymieniono wcześniejsze `SelectKBest` w `core`, `benchmark` i selekcji non-IFN `ifn_ablation`; `get_support()` i `scores_` pozostają zgodne z dotychczasowymi raportami.
- Dodano `external-pbmc3k-prepare`: pobieranie raw PBMC3k i processed PBMC3k, dopasowanie adnotacji `louvain` po barcode, normalizacja całkowitą sumą UMI.
- Dodano `external-validate`: tuning na Kang z podziałem donorowym; zamrożona predykcja na PBMC3k, audyt zgodności genów i raport czterech typów.
- Dodano cztery testy regresyjne obejmujące selekcję cech, surowe UMI, niezależność treningu od zewnętrznych etykiet i minimalny overlap genów.
- Wszystkie 48 testów przechodzą w środowisku Linux (scikit-learn 1.8).
- Full Kang → PBMC3k biological benchmark **NOT RUN** w środowisku przygotowania paczki.
