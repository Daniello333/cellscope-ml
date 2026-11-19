# CellScope ML — Portfolio overview

**Area:** single-cell bioinformatics · explainable baseline machine learning · Python software engineering
**Status:** research / demonstration application, not a clinical classifier.

## Problem and engineering approach

Cell-type classification in single-cell RNA-seq is easy to overestimate if cells from the same donor appear in both train and test splits. CellScope ML provides a local Streamlit interface and CLI for training logistic-regression models on known cell types, inspecting holdout metrics and exporting portable JSON models.

Main workflow: validated CSV/H5AD input → explicit raw-count or processed-expression path → training-only gene selection and scaling → logistic regression → group-disjoint holdout where donor labels exist → probability and metric reporting → JSON export.

## Verifiable evidence bundled with source

- `src/cellscope_ml/data/kang2018_ctrl_reference_validation.json`: reported **macro F1 0.9947**, **accuracy 0.995** on one held-out split of **600 cells / 2 donors**, trained on **1,800 cells / 6 donors**, for **4 known immune-cell classes**. This is an internal holdout from a single dataset, **not external clinical validation**.
- `examples/demo_output/train/validation.json`: synthetic data demonstrate end-to-end behavior and should **not** be used as biological model-quality evidence.
- `examples/demo_v08_ifn_results/metrics.json`: synthetic gene-panel ablation illustration (not causal gene knockout or generalizable effect estimate).
- `tests/`: automated verification for data handling, evaluation, and the Studio.

## Reproducibility and limitations

Start with the [README](README.md). To test from a clean environment, install `pip install -e '.[test,app]'` and run `python -m pytest -q`. Do not commit local `.venv`, large real-world `.h5ad`, credentials or patient data.

The `uncertain` flag is a confidence heuristic, not a validated open-set recognition algorithm. Reported model probabilities are uncalibrated; unseen cohorts, protocols, annotation standards and batch effects can degrade performance.
