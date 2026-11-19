"""Input validation, training, inference and interpretation.

For reproducible prototyping, not clinical classification.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .feature_selection import NonconstantKBest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MAX_VALUES = 12_000_000  # Dense baseline intentionally bounded in v0.1.


def _make_dense(matrix):
    """Convert modestly sized matrices; refuse unsafe dense allocations."""
    if matrix.shape[0] * matrix.shape[1] > MAX_VALUES:
        raise ValueError(
            f"Matrix {matrix.shape} exceeds the MVP limit of {MAX_VALUES:,} values. "
            "Use a subset for now; sparse streaming is planned for a later version."
        )
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("Gene expression must be a finite, 2D numeric matrix.")
    return array


def read_expression(path: str | Path, label: str | None = None, group: str | None = None):
    """Read either a CSV (metadata + gene columns) or AnnData .h5ad file."""
    path = Path(path)
    # Common non-expression metadata must never accidentally enter as gene features.
    reserved = {"cell_id", "cell_type", "donor", "condition", "stim", "replicate", "batch", "patient_id", "sample_id", "study_id", "tissue",
                "n_counts", "n_genes", "pct_mito", "total_counts", "n_genes_by_counts",
                "detected_genes", "mito_pct", "pass_qc"}
    if label:
        reserved.add(label)
    if group:
        reserved.add(group)
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
        if frame.columns.has_duplicates:
            raise ValueError("CSV has duplicate column names.")
        genes = [c for c in frame.columns if c not in reserved]
        # Additional string-valued annotations are metadata, not gene expression.
        genes = [c for c in genes if pd.api.types.is_numeric_dtype(frame[c]) ]
        if not genes:
            raise ValueError("No gene columns found in CSV.")
        try:
            matrix = _make_dense(frame.loc[:, genes].to_numpy(dtype=np.float32))
        except (TypeError, ValueError) as e:
            raise ValueError("All gene columns must be numeric and finite.") from e
        ids = frame["cell_id"].astype(str).to_numpy() if "cell_id" in frame else np.array([f"cell_{i}" for i in range(len(frame))])
        metadata = frame
    elif path.suffix.lower() == ".h5ad":
        try:
            import anndata as ad
        except ImportError as e:
            raise ImportError("Reading .h5ad requires: pip install -e '.[h5ad]'") from e
        adata = ad.read_h5ad(path)
        genes = list(map(str, adata.var_names))
        ids = np.asarray(adata.obs_names.astype(str))
        matrix = _make_dense(adata.X)
        metadata = adata.obs
    else:
        raise ValueError("Supported inputs: .csv or .h5ad")
    if len(set(genes)) != len(genes):
        raise ValueError("Gene names must be unique.")
    if len(set(ids)) != len(ids):
        raise ValueError("Cell identifiers must be unique.")
    for field in (label, group):
        if field and field not in metadata.columns:
            raise ValueError(f"Column '{field}' not found in cell metadata.")
        if field and metadata[field].isna().any():
            raise ValueError(f"Column '{field}' contains missing values.")
    targets = metadata[label].astype(str).to_numpy() if label else None
    groups = metadata[group].astype(str).to_numpy() if group else None
    return matrix, np.asarray(genes), ids, targets, groups


def scale_counts(X: np.ndarray, mode: str) -> np.ndarray:
    """Perform per-cell total-count normalization + log1p, or retain processed input.

    Both operations are per-cell and do not estimate parameters from held-out cells.
    """
    if mode == "processed":
        return X.copy()
    if mode != "counts":
        raise ValueError("input_scale must be 'processed' or 'counts'.")
    if np.any(X < 0):
        raise ValueError("Raw counts cannot be negative.")
    totals = X.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("Raw counts contain cells with zero library size.")
    return np.log1p(X / totals * 10000.0).astype(np.float32)


def split_data(y: np.ndarray, groups: np.ndarray | None, test_fraction: float = 0.25, seed: int = 42):
    """Use a donor-disjoint holdout whenever donor metadata is available."""
    all_indices = np.arange(len(y))
    if len(set(y)) < 2:
        raise ValueError("At least two cell types are required.")
    if groups is None:
        counts = pd.Series(y).value_counts()
        if min(counts) < 2:
            raise ValueError("Each class requires at least two cells for stratified splitting.")
        return train_test_split(all_indices, test_size=test_fraction, random_state=seed, stratify=y)
    if len(set(groups)) < 2:
        raise ValueError("At least two independent groups/donors are needed.")
    splitter = GroupShuffleSplit(n_splits=150, test_size=test_fraction, random_state=seed)
    # Keep all known classes in train; prefer every class represented in test too.
    fallback = None
    for i_train, i_test in splitter.split(all_indices, y, groups):
        if set(y[i_train]) != set(y):
            continue
        if set(y[i_test]) == set(y):
            return i_train, i_test
        if fallback is None:
            fallback = i_train, i_test
    if fallback is not None:
        return fallback
    raise ValueError("Cannot create a grouped train/test split retaining all classes in train.")


def train(input_path: str | Path, out: str | Path, label: str = "cell_type",
          group: str | None = None, input_scale: str = "processed",
          n_genes: int = 100, test_fraction: float = 0.25,
          threshold: float = 0.65, seed: int = 42) -> dict:
    if not (0.0 < test_fraction < 1.0):
        raise ValueError("test_fraction must be between 0 and 1.")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be between 0 and 1.")
    if n_genes < 1:
        raise ValueError("n_genes must be positive.")
    X, genes, ids, y, groups = read_expression(input_path, label, group)
    X = scale_counts(X, input_scale)
    idx_train, idx_test = split_data(y, groups, test_fraction, seed)
    n_keep = min(n_genes, len(genes))
    model = Pipeline([
        ("select", NonconstantKBest(k=n_keep)),
        ("scale", StandardScaler()),
        ("classify", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=seed)),
    ])
    model.fit(X[idx_train], y[idx_train])
    predicted = model.predict(X[idx_test])
    proba = model.predict_proba(X[idx_test])
    confidence = proba.max(axis=1)
    labels = list(model.named_steps["classify"].classes_)
    results = {
        "n_cells": int(len(y)), "n_genes": int(len(genes)),
        "n_train": int(len(idx_train)), "n_test": int(len(idx_test)),
        "test_macro_f1": float(f1_score(y[idx_test], predicted, average="macro", zero_division=0)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y[idx_test], predicted)),
        "class_report": classification_report(y[idx_test], predicted, labels=labels, output_dict=True, zero_division=0),
        "split_strategy": "group_holdout" if groups is not None else "stratified_random",
        "train_groups": sorted(set(groups[idx_train])) if groups is not None else None,
        "test_groups": sorted(set(groups[idx_test])) if groups is not None else None,
        "confidence_threshold": threshold,
        "accepted_fraction": float(np.mean(confidence >= threshold)),
        "note": "Maximum model probability is not calibrated; no clinical interpretation.",
    }
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    artifact = {"pipeline": model, "gene_names": genes.tolist(), "input_scale": input_scale,
                "labels": labels, "threshold": threshold, "version": "0.2.0"}
    joblib.dump(artifact, output / "model.joblib")
    (output / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame({"cell_id": ids[idx_test], "truth": y[idx_test], "prediction": predicted,
                  "confidence": confidence, "status": np.where(confidence >= threshold, "accepted", "uncertain")}).to_csv(output / "holdout_predictions.csv", index=False)
    selected = genes[model.named_steps["select"].get_support()]
    coefficients = model.named_steps["classify"].coef_
    # Binary logistic regression exposes one coefficient row for two classes.
    if len(labels) == 2:
        coefficient_rows = [(labels[1], coefficients[0]), (labels[0], -coefficients[0])]
    else:
        coefficient_rows = zip(labels, coefficients)
    ranked = []
    for cls, coefs in coefficient_rows:
        for idx in np.argsort(-np.abs(coefs))[:min(20, len(selected))]:
            ranked.append({"cell_type": cls, "gene": str(selected[idx]),
                           "standardized_coefficient": float(coefs[idx])})
    pd.DataFrame(ranked).to_csv(output / "important_genes.csv", index=False)
    cm = confusion_matrix(y[idx_test], predicted, labels=labels)
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.1), max(5, len(labels) * 0.9)))
    ax.imshow(cm, cmap="Blues")
    ax.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)),
           xticklabels=labels, yticklabels=labels, xlabel="Predicted cell type",
           ylabel="True cell type", title="Held-out confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    return results


def predict(input_path: str | Path, model_path: str | Path, out: str | Path,
            threshold: float | None = None) -> pd.DataFrame:
    # Only load models from a trusted source. joblib uses pickle internally.
    artifact = joblib.load(model_path)
    X, genes, ids, _, _ = read_expression(input_path)
    original = list(map(str, artifact["gene_names"]))
    positions = {gene: idx for idx, gene in enumerate(genes)}
    missing = [gene for gene in original if gene not in positions]
    if missing:
        raise ValueError(f"Prediction input is missing {len(missing)} training genes; examples: {missing[:5]}")
    X = X[:, [positions[g] for g in original]]
    X = scale_counts(X, artifact["input_scale"])
    proba = artifact["pipeline"].predict_proba(X)
    classes = artifact["pipeline"].classes_
    index = proba.argmax(axis=1)
    confidence = proba.max(axis=1)
    cutoff = artifact["threshold"] if threshold is None else threshold
    if not (0.0 <= cutoff <= 1.0):
        raise ValueError("threshold must be between 0 and 1.")
    frame = pd.DataFrame({"cell_id": ids, "predicted_cell_type": classes[index],
                          "confidence": confidence, "status": np.where(confidence >= cutoff, "accepted", "uncertain")})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    return frame


def make_synthetic_demo(path: str | Path, seed: int = 42) -> Path:
    """Produce clearly SYNTHETIC marker-expression data to test the software."""
    rng = np.random.default_rng(seed)
    classes = ["B_cell", "T_cell", "Monocyte"]
    markers = ["MS4A1", "CD79A", "CD79B", "CD3D", "CD3E", "TRAC", "LYZ", "S100A8", "FCN1"]
    genes = markers + [f"GENE_{i:03d}" for i in range(45)]
    records = []
    for donor in range(1, 7):
        for class_index, cls in enumerate(classes):
            for replicate in range(40):
                values = rng.normal(loc=0.6, scale=0.2, size=len(genes)).astype(np.float32)
                # Donor-specific variation; genuinely predictive cell-type markers.
                values += rng.normal(0, 0.06)
                values[3 * class_index: 3 * class_index + 3] += 2.5
                values = np.maximum(values, 0)
                row = {"cell_id": f"donor{donor}_{cls}_{replicate}", "donor": f"donor{donor}", "cell_type": cls}
                row.update(zip(genes, values.tolist()))
                records.append(row)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(destination, index=False)
    return destination
