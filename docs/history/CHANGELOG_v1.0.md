# v1.0 — Studio

- Added a local Streamlit UI with training, prediction, and export workflow.
- Added a portable JSON-only logistic regression model format; avoids untrusted joblib/pickle loading in UI.
- Validated CSV/H5AD input processing, strict gene matching, full-library CP10K normalization for raw counts.
- Donor-disjoint holdout testing with final model refit clearly labelled; cell-level split only when groups absent.
- Added prediction confidence flags, class probabilities, model/report downloads and histogram.
- Added synthetic zero-download examples, automated tests, Windows launcher, README and Polish instructions.
- Maintained all legacy research commands without presenting experimental unknown-cell detection as validated.
