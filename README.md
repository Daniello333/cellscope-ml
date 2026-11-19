# CellScope ML v1.0 — Bioinformatics ML Studio

**Complete research application for exploratory scRNA-seq cell-type annotation.** Local web UI in Streamlit, Python API, command-line tools, reproducible training/holdout evaluation, and safe portable logistic-regression models. Includes the entire historical v0.9.2 CLI research workflow.

> **Not a clinical device.** The deployed classifier recognizes *only the types it was trained on*. The `uncertain` label is a low-confidence flag, **not** a validated unknown-cell-type prediction. The historic open-set experiments remain exploratory and are not exposed as a production annotation method.

## Quick start — Windows / PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[app,test]"
.\.venv\Scripts\python.exe -m pytest -q tests/test_studio.py
.\.venv\Scripts\python.exe -m cellscope_ml.studio_launcher
```

The last command opens a local Streamlit app at `http://127.0.0.1:8501`. It does not require PowerShell script activation.

1. Tab **Trening** → select **Przykład syntetyczny** → train.
2. Tab **Klasyfikacja** → upload `examples/demo_query.csv` → classify.
3. Download `cellscope_model.cellscope.json` and `cellscope_report.zip`.
4. Alternatively choose the bundled **Kang 2018 reference model (4 immune-cell classes)** on the prediction tab. Its holdout performance was estimated on two held-out Kang donors; independent generalization cannot be assumed.
5. Replace the demo with your **own annotated, log1p(CP10K)-normalised** `.csv`/`.h5ad` training and query data. Choose the right input mode for each file.

Alternate installed commands: `cellscope-studio` launches the UI, `cellscope-studio-cli` handles scripted portable model training and inference. Legacy `cellscope` commands remain available.

## CLI (portable JSON, avoids unsafe pickle loading)

```powershell
.\.venv\Scripts\python.exe -m cellscope_ml.studio_cli train --input src\cellscope_ml\data\demo_train.csv --out example_model --genes 30
.\.venv\Scripts\python.exe -m cellscope_ml.studio_cli predict --model example_model\model.cellscope.json --input examples\demo_query.csv --out example_predictions
```

### Input requirements

**Wide CSV:** one cell per row, numeric gene columns (`CD79A`, `CD3D`, `LYZ`, etc.). Metadata fields e.g. `cell_id`, `cell_type`, `donor` are not used as gene features. **H5AD:** expression in `.X`, gene IDs in `.var_names`, labels/donor in `.obs`. Cell and gene IDs must be unique.

- **processed:** gene values must be nonnegative `log1p(10,000 × gene_UMI / all_gene_UMI_total)` on both train and prediction data. Scaled `.X` matrices, z scores, TPM, and arbitrary logs are **not automatically compatible**.
- **counts:** `.h5ad` always normalises using full-row UMI counts over **all** genes before selecting model genes. CSV counts require `total_counts` from the full transcriptome, or explicit declaration that all assayed genes are included. Otherwise normalization would be invalid.
- Prediction data **must contain each model-selected gene**, matching exact names and normalized units. Missing genes are never imputed silently. No file or model code is executed by the portable-model loader.
- Memory/size guardrail: 120 MB max upload, 12 million elements max dense matrix at the selection point. For larger datasets, prefilter/split into chunks.

### Training / validation behavior

- Logistic regression, training-only `NonconstantKBest` ANOVA feature selection, training-only standardization, balanced class weights.
- When donor/group metadata is supplied, uses a **donor-disjoint holdout**. If no donors are supplied, falls back to a cell-stratified split and issues a warning.
- Holdout is evaluated on model fitted only to training partition. The **exported model is refitted on all provided training cells**, so holdout metrics do not measure that exact final fitted model.
- Model probabilities are **not calibrated**. The fixed 0.65 acceptance threshold is a user-facing screening rule, not a biologically validated rejection threshold.
- Evaluation with labels is **closed-set**: novel/other reference labels are excluded from known-class metrics and explicitly counted.

### Security / provenance

- Use `model.cellscope.json` for sharing and loading models (plain JSON coefficients/scaler metadata). Historical `.joblib` support remains in legacy CLI but is **not loaded by the Studio UI**, since untrusted pickle files can execute arbitrary code.
- Run Streamlit on `127.0.0.1` only; do not host publicly without independent security review. Do not upload identifiable or restricted human sample data unless authorized.
- This repository includes **synthetic** demo training/test data; demonstration accuracy is not a biological result.
- Historic real-data benchmarks: Kang 2018, PBMC3k. Their previous quantitative findings are described in earlier analysis notes; they are not blanket guarantees for unrelated studies.

## Project structure

```text
src/cellscope_ml/studio.py             # validation, normalization, fit, portable model + inference
src/cellscope_ml/studio_app.py         # Streamlit app
src/cellscope_ml/studio_cli.py         # command-line training / inference
src/cellscope_ml/studio_launcher.py    # local app launcher
src/cellscope_ml/data/demo_train.csv   # clearly synthetic training dataset
src/cellscope_ml/data/kang2018_ctrl_reference.cellscope.json # public Kang-trained research reference
examples/demo_query.csv               # clearly synthetic query dataset
src/cellscope_ml/*.py                 # legacy research modules and algorithms
tests/test_studio.py                   # v1.0 verification tests
```

See `FINALNE_INSTRUKCJE_PL.md` for Polish instructions, known limitations, and roadmap.
