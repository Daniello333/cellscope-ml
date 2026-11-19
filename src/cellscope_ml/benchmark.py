"""Leakage-aware classifier comparison and confidence analysis.

Data handling:
- One locked outer holdout, never consulted for algorithm/parameter selection.
- Model comparison, hyperparameter tuning and calibration are restricted to outer train.
- Any supervised feature selection is inside the training pipeline.
- When groups are supplied, both outer holdout and inner CV separate the groups.

The processed PBMC example itself was globally preprocessed upstream. This tool
cannot undo such upstream normalization; no cross-donor generalization is claimed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from .feature_selection import NonconstantKBest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .core import read_expression, scale_counts, split_data

AVAILABLE_MODELS = ("logistic", "forest", "histgrad")


def _candidate(name: str, k_values: list[int], seed: int):
    if name == "logistic":
        estimator = LogisticRegression(class_weight="balanced", max_iter=1800,
                                       random_state=seed)
        grid = {"select__k": k_values, "classify__C": [0.3, 3.0]}
    elif name == "forest":
        estimator = RandomForestClassifier(n_estimators=120, class_weight="balanced_subsample",
                                           random_state=seed, n_jobs=1)
        grid = {"select__k": k_values, "classify__min_samples_leaf": [1, 3]}
    elif name == "histgrad":
        estimator = HistGradientBoostingClassifier(max_iter=70, learning_rate=0.08,
                                                  max_leaf_nodes=15, l2_regularization=1.0,
                                                  random_state=seed)
        grid = {"select__k": k_values}
    else:
        raise ValueError(f"Unsupported model {name!r}; choose {AVAILABLE_MODELS}.")
    # In all models the feature selector sees only the corresponding training fold.
    steps = [("select", NonconstantKBest(k=min(k_values)))]
    if name == "logistic":
        steps.append(("scale", StandardScaler()))
    steps.append(("classify", estimator))
    return Pipeline(steps), grid


def _folds(y_train: np.ndarray, groups_train: np.ndarray | None,
           folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    if folds < 2:
        raise ValueError("--folds must be at least 2.")
    counts = pd.Series(y_train).value_counts()
    if counts.min() < folds:
        raise ValueError(f"Class with only {counts.min()} train cells cannot support {folds}-fold CV. "
                         "Reduce --folds or use more data.")
    if groups_train is None:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    else:
        if len(set(groups_train)) < folds:
            raise ValueError("Not enough TRAINING donors/studies for grouped CV; "
                             "reduce --folds or obtain more donors.")
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    indices = list(splitter.split(np.zeros(len(y_train)), y_train, groups_train))
    all_labels = set(y_train)
    for tr, val in indices:
        # CalibratedClassifierCV requires every class in its calibration folds.
        if set(y_train[tr]) != all_labels or set(y_train[val]) != all_labels:
            raise ValueError("Not every CV fold has all cell types in train AND validation. "
                             "Try --folds 2, or increase the per-donor representation of rare types.")
        if groups_train is not None and not set(groups_train[tr]).isdisjoint(set(groups_train[val])):
            raise AssertionError("Grouped cross-validation mixed groups.")
    return indices


def _probability_ece(y_true, proba, classes, bins: int = 10) -> float:
    """Confidence-based expected calibration error (descriptive, small-data sensitive)."""
    truth = np.asarray(y_true)
    confidence = proba.max(axis=1)
    pred = np.asarray(classes)[proba.argmax(axis=1)]
    accuracy = (pred == truth).astype(float)
    boundaries = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for i in range(bins):
        keep = ((confidence >= boundaries[i]) &
                ((confidence < boundaries[i + 1]) if i < bins - 1 else (confidence <= boundaries[i + 1])))
        if keep.any():
            ece += keep.mean() * abs(float(accuracy[keep].mean()) - float(confidence[keep].mean()))
    return float(ece)


def _probability_brier(y_true, proba, classes) -> float:
    """Multiclass Brier score = mean sum_c (p_c - 1[y=c])**2."""
    true_class_index = pd.Index(classes).get_indexer(y_true)
    if (true_class_index < 0).any():
        raise ValueError("Test set contains cell type unknown to the trained classifier.")
    target = np.eye(len(classes))[true_class_index]
    return float(np.mean(np.sum((proba - target) ** 2, axis=1)))


def _coverage_table(y_true, proba, classes, thresholds) -> pd.DataFrame:
    confidence = proba.max(axis=1)
    prediction = np.asarray(classes)[proba.argmax(axis=1)]
    rows = []
    for t in thresholds:
        chosen = confidence >= t
        rows.append({"threshold": float(t), "accepted_n": int(chosen.sum()),
                     "coverage": float(chosen.mean()),
                     "accepted_accuracy": (float(np.mean(prediction[chosen] == y_true[chosen]))
                                           if chosen.any() else None),
                     "accepted_errors": int(np.sum(prediction[chosen] != y_true[chosen]))})
    return pd.DataFrame(rows)


def _figures(out: Path, y_true, predicted, classes, proba, coverage: pd.DataFrame):
    cm = confusion_matrix(y_true, predicted, labels=classes)
    fig, ax = plt.subplots(figsize=(max(7, len(classes) * 1.05), max(5, len(classes) * 0.9)))
    ax.imshow(cm, cmap="Blues")
    ax.set(xticks=np.arange(len(classes)), yticks=np.arange(len(classes)),
           xticklabels=classes, yticklabels=classes,
           xlabel="Predicted type", ylabel="True type", title="Held-out confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    confidence = proba.max(axis=1)
    correct = np.asarray(predicted) == np.asarray(y_true)
    bin_edges = np.linspace(0, 1, 11)
    x, y, n = [], [], []
    for i in range(10):
        mask = ((confidence >= bin_edges[i]) &
                ((confidence < bin_edges[i + 1]) if i < 9 else confidence <= bin_edges[i + 1]))
        if mask.any():
            x.append(confidence[mask].mean())
            y.append(correct[mask].mean())
            n.append(mask.sum())
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Ideal")
    ax.scatter(x, y, s=np.maximum(n, 1) * 7, label="Holdout bins (size = n)")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted confidence",
           ylabel="Observed accuracy", title="Confidence reliability (descriptive)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "reliability.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    valid = coverage.dropna(subset=["accepted_accuracy"])
    ax.plot(valid["coverage"], valid["accepted_accuracy"], marker="o")
    ax.set(xlim=(0, 1.01), ylim=(0, 1.01), xlabel="Fraction accepted",
           ylabel="Accuracy among accepted", title="Selective accuracy vs coverage")
    fig.tight_layout()
    fig.savefig(out / "selective_accuracy.png", dpi=150)
    plt.close(fig)


def _genes_from_pipeline(base, genes, classes, out: Path):
    """Coefficients from the refit (uncalibrated) logistic estimator, if applicable."""
    classifier = base.named_steps["classify"]
    chosen = np.asarray(genes)[base.named_steps["select"].get_support()]
    if isinstance(classifier, RandomForestClassifier):
        rows = [{"gene": str(g), "importance": float(value), "importance_method": "forest_impurity_global"}
                for g, value in zip(chosen, classifier.feature_importances_)]
        pd.DataFrame(rows).sort_values("importance", ascending=False).to_csv(
            out / "important_genes.csv", index=False)
        (out / "important_genes_README.txt").write_text(
            "Forest feature importance is global impurity-based importance from the base "
            "training-refit model, not per-class effects, causality, or attributions from "
            "the calibrated ensemble. Correlated genes and feature variance can bias rankings.\n",
            encoding="utf-8")
        return
    if not isinstance(classifier, LogisticRegression):
        (out / "important_genes_README.txt").write_text(
            "For HistGradientBoosting this version does not compute gene importance. "
            "Do not interpret absence of ranked genes as absence of a biological signal.\n",
            encoding="utf-8")
        return
    coefficients = classifier.coef_
    if len(classes) == 2:
        rows = [(classes[0], -coefficients[0]), (classes[1], coefficients[0])]
    else:
        rows = list(zip(classes, coefficients))
    ranked = []
    for label, weights in rows:
        for j in np.argsort(-np.abs(weights))[:min(20, len(chosen))]:
            ranked.append({"cell_type": label, "gene": str(chosen[j]),
                           "standardized_coefficient": float(weights[j])})
    pd.DataFrame(ranked).to_csv(out / "important_genes.csv", index=False)


def benchmark(input_path: str | Path, out: str | Path, *, label: str = "cell_type",
              group: str | None = None, input_scale: str = "processed", n_genes: int = 100,
              test_fraction: float = 0.25, threshold: float = 0.65, seed: int = 42,
              folds: int = 3, models: Sequence[str] = ("logistic", "forest"),
              calibration: bool = True) -> dict:
    """Benchmark with isolated holdout and training-only CV, then optional sigmoid calibration."""
    if n_genes <= 0:
        raise ValueError("--n-genes must be positive.")
    if not 0 < test_fraction < 1:
        raise ValueError("--test-fraction must be between 0 and 1.")
    if not 0 <= threshold <= 1:
        raise ValueError("--threshold must be between 0 and 1.")
    if not models or len(set(models)) != len(models) or set(models) - set(AVAILABLE_MODELS):
        raise ValueError(f"Choose unique models from {AVAILABLE_MODELS}.")
    X, genes, ids, y, groups = read_expression(input_path, label, group)
    X = scale_counts(X, input_scale)
    train_i, test_i = split_data(y, groups, test_fraction, seed)
    X_tr, y_tr = X[train_i], y[train_i]
    g_tr = groups[train_i] if groups is not None else None
    splits = _folds(y_tr, g_tr, folds, seed)
    chosen_k = sorted(set([min(50, n_genes, X.shape[1]), min(n_genes, X.shape[1])]))

    comparisons = []
    searches = {}
    for name in models:
        estimator, grid = _candidate(name, chosen_k, seed)
        search = GridSearchCV(estimator, grid, scoring="f1_macro", cv=splits,
                              refit=True, n_jobs=1, error_score="raise")
        search.fit(X_tr, y_tr)
        searches[name] = search
        comparisons.append({"model": name, "cv_macro_f1_mean": float(search.best_score_),
                            "cv_macro_f1_std": float(search.cv_results_["std_test_score"][search.best_index_]),
                            "best_params": json.dumps(search.best_params_, sort_keys=True)})
    ranking = pd.DataFrame(comparisons).sort_values(
        ["cv_macro_f1_mean", "model"], ascending=[False, True]).reset_index(drop=True)
    champion = str(ranking.iloc[0]["model"])
    best_search = searches[champion]
    base = best_search.best_estimator_
    if calibration:
        # Each fold calibrates a fresh pipeline on its own, DISJOINT validation fold.
        classifier = CalibratedClassifierCV(estimator=base, cv=splits, method="sigmoid", ensemble=True)
        classifier.fit(X_tr, y_tr)
    else:
        classifier = base

    X_test, y_test = X[test_i], y[test_i]
    proba = classifier.predict_proba(X_test)
    classes = classifier.classes_
    pred = np.asarray(classes)[proba.argmax(axis=1)]
    confidence = proba.max(axis=1)
    acceptance = confidence >= threshold
    coverage = _coverage_table(y_test, proba, classes, [0.0, 0.5, 0.65, 0.75, 0.85, 0.95])
    metrics = {
        "version": "0.3.0", "n_cells": int(len(y)), "n_genes": int(len(genes)),
        "n_train": int(len(train_i)), "n_test": int(len(test_i)),
        "n_classes": len(classes),
        "test_macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "test_accuracy": float(accuracy_score(y_test, pred)),
        "test_multiclass_brier": _probability_brier(y_test, proba, classes),
        "test_ece_10_bins": _probability_ece(y_test, proba, classes),
        "selected_model": champion,
        "selected_params": best_search.best_params_,
        "selection_cv_macro_f1": float(best_search.best_score_),
        "split_strategy": "group_holdout" if groups is not None else "stratified_random",
        "inner_cv": "StratifiedGroupKFold" if groups is not None else "StratifiedKFold",
        "cv_folds": int(folds),
        "train_groups": sorted(set(g_tr)) if g_tr is not None else None,
        "test_groups": sorted(set(groups[test_i])) if groups is not None else None,
        "calibration": "sigmoid_cv_train_only" if calibration else "none",
        "confidence_threshold": float(threshold),
        "accepted_n": int(acceptance.sum()),
        "accepted_accuracy": float(np.mean(pred[acceptance] == y_test[acceptance])) if acceptance.any() else None,
        "accepted_fraction": float(np.mean(acceptance)),
        "class_report": classification_report(y_test, pred, labels=classes, output_dict=True, zero_division=0),
        "limitations": [
            "Small test classes cause unstable per-class metrics; no independent cohort if group omitted.",
            "Upstream preprocessed input can contain leakage or batch effects beyond this pipeline.",
            "Calibration improves probability estimates only when supported by adequate representative data.",
            "One holdout is not proof of cross-study generalization; neither ECE nor a threshold detects unseen cell types reliably.",
            "Do not tune choices using this holdout repeatedly; collect a new independent test cohort."
        ]
    }
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(output / "model_comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, max(2.5, 0.8 * len(ranking) + 1.3)))
    ax.barh(ranking["model"], ranking["cv_macro_f1_mean"],
            xerr=ranking["cv_macro_f1_std"], capsize=3)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="Train-only CV macro F1 (mean ± fold std)",
           title="Algorithm selection without using outer test labels")
    fig.tight_layout()
    fig.savefig(output / "model_comparison.png", dpi=150)
    plt.close(fig)
    pd.DataFrame({"cell_id": ids[test_i], "truth": y_test, "prediction": pred,
                  "confidence": confidence,
                  "status": np.where(acceptance, "accepted", "uncertain")}).to_csv(
                      output / "holdout_predictions.csv", index=False)
    coverage.to_csv(output / "threshold_coverage.csv", index=False)
    pd.DataFrame(proba, columns=[f"p::{c}" for c in classes]).assign(cell_id=ids[test_i]).to_csv(
        output / "holdout_probabilities.csv", index=False)
    _figures(output, y_test, pred, classes, proba, coverage)
    _genes_from_pipeline(base, genes, classes, output)
    artifact = {"pipeline": classifier, "gene_names": list(map(str, genes)),
                "input_scale": input_scale, "labels": list(map(str, classes)),
                "threshold": threshold, "version": "0.3.0"}
    joblib.dump(artifact, output / "model.joblib")
    (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics
