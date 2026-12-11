# CellScope ML

**Single-cell RNA-seq annotation with donor-aware evaluation**

[![Python tests](https://github.com/Daniello333/cellscope-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/Daniello333/cellscope-ml/actions/workflows/tests.yml)

CellScope ML is a Python application for training and evaluating classifiers on annotated scRNA-seq datasets. It provides a local Streamlit interface, a command-line workflow and portable model files for predicting **known** cell types.

When donor IDs are available, the workflow holds out entire donors and selects genes using only training data. This tests transfer to unseen donors within the dataset without mixing cells from the same donor across the split.

## Features

- Train a logistic-regression classifier on annotated CSV or H5AD expression data.
- Select genes and standardize expression within the training partition to avoid data leakage.
- Use donor-disjoint holdout evaluation when donor IDs are available.
- Review class probabilities and prediction confidence in Streamlit.
- Export model parameters as JSON and predictions as CSV/ZIP.
- Run the earlier command-line experiments on condition shift, feature selection and open-set uncertainty.

## Run locally

Requires Python 3.10+ (CI covers 3.11 and 3.12). From the repository root in PowerShell:

~~~powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[app,test]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m cellscope_ml.studio_launcher
~~~

The interface runs locally at `http://127.0.0.1:8501`. It does not require activating the virtual environment.

**First run:** train on the built-in synthetic example, then open the prediction tab and load `examples/demo_query.csv`. The resulting model and classification report can be downloaded from the interface.

For command-line training and prediction:

~~~powershell
.\.venv\Scripts\python.exe -m cellscope_ml.studio_cli train --input src\cellscope_ml\data\demo_train.csv --out example_model --genes 30
.\.venv\Scripts\python.exe -m cellscope_ml.studio_cli predict --model example_model\model.cellscope.json --input examples\demo_query.csv --out example_predictions
~~~

## Data requirements

**CSV:** one cell per row, numerical gene-expression columns and optional `cell_id`, `cell_type` and `donor` metadata. **H5AD:** expression in `.X`, genes in `.var_names` and labels/donor metadata in `.obs`.

- Processed expression must use compatible `log1p(CP10K)` normalization, calculated from full-library UMI counts. Arbitrarily scaled values, TPM and z-scores are not interchangeable with this input.
- For raw H5AD counts, normalization uses each cell’s full-library count. CSV raw counts need full-library `total_counts` unless all measured genes are present.
- Prediction data must contain the selected training genes with matching names and scale. The application rejects missing features rather than silently filling them.
- Uploads are limited to 120 MB; dense operations are also guarded by a matrix-size limit.

## Method and evaluation

The main classifier uses logistic regression with balanced class weights, training-only ANOVA-based gene selection and standardization. When donor IDs are available, the holdout excludes entire donors. Without donor metadata, the app falls back to a cell-stratified split and reports the limitation.

The bundled Kang 2018 reference model covers four immune-cell classes. A single donor-disjoint holdout on **600 cells from two donors** recorded **accuracy 0.995** and **macro F1 0.9947**. The exported final reference model was refitted on all 2,400 available cells. These holdout metrics therefore describe the evaluation split, not a separate test of that refitted model.

Model probabilities are uncalibrated. The `uncertain` label uses a fixed confidence threshold; it does not reliably identify a cell type absent from training. The Kang measurements are an internal evaluation on one annotated dataset, not evidence of clinical performance or generalization to unrelated cohorts.

## Repository layout

| Path | Purpose |
| --- | --- |
| [`src/cellscope_ml/studio.py`](src/cellscope_ml/studio.py) | Input processing, training, validation and inference |
| [`src/cellscope_ml/studio_app.py`](src/cellscope_ml/studio_app.py) | Streamlit interface |
| [`src/cellscope_ml/studio_cli.py`](src/cellscope_ml/studio_cli.py) | CLI training and prediction |
| [`src/cellscope_ml/`](src/cellscope_ml/) | Earlier research experiments and shared utilities |
| [`tests/`](tests/) | Automated tests |
| [`examples/`](examples/) | Synthetic inputs, demonstration outputs and research figures |
| [`PORTFOLIO.md`](PORTFOLIO.md) | Compact technical project summary |
| [`FINALNE_INSTRUKCJE_PL.md`](FINALNE_INSTRUKCJE_PL.md) | Instrukcja po polsku |
| [`docs/history/`](docs/history/) | Notes from earlier research versions |

## Use and limitations

This software is intended for exploratory research. Predictions require reference annotations consistent with the training classes. Dataset shift, batch effects and annotation differences can reduce accuracy.

The Streamlit app is intended for local use on `127.0.0.1`; it has no authentication or hardened deployment configuration. The UI loads model coefficients from JSON rather than deserializing uploaded pickle files. See [`SECURITY.md`](SECURITY.md) for additional details.

**Author:** Daniel Drabik
