# CellScope ML — project notes

**Single-cell RNA-seq · Python · scikit-learn · Streamlit**

## Problem

Evaluating a cell-type classifier on a random split of cells can give misleading results when cells from the same donor occur in both training and test sets. CellScope ML treats donor identity as a grouping variable wherever that information is available.

## Approach

The workflow combines input validation for CSV/H5AD, explicit expression normalization, training-only gene selection, logistic regression and donor-disjoint evaluation. A Streamlit interface provides training, prediction, probability inspection and model export.

The interface saves model coefficients and preprocessing metadata in JSON. Legacy command-line modules cover condition shift, interferon-marker ablation and exploratory unknown-cell detection.

## Evaluation data

| Dataset | Evaluation | Result |
| --- | --- | --- |
| Kang 2018 reference model | One donor-disjoint holdout, 600 cells from 2 donors, four known cell classes | Accuracy **0.995**, macro F1 **0.9947** |
| Synthetic examples | Automated checks of input processing, training and prediction | Software verification only |

The final reference model is refitted on all 2,400 training cells. The reported holdout metrics therefore characterize the earlier evaluation split. They are not independent validation on unrelated biological samples.

## Code and reproducibility

- [Main README and installation](README.md)
- [Source package](src/cellscope_ml/) and [test suite](tests/)
- [Sample inputs and outputs](examples/)
- [Continuous integration](https://github.com/Daniello333/cellscope-ml/actions)

The model predicts classes present in its reference data. The `uncertain` label is based on an uncalibrated probability threshold, not a validated open-set method. Dataset shift and inconsistent source annotations remain important limitations.
