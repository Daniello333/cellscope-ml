"""Raw single-cell count QC with transparent, user-controlled thresholds.

QC is intentionally separate from modelling to prevent accidental filtering of
scaled data and to make each retained/dropped cell auditable. Not a doublet
finder or full per-sample scRNA-seq QC workflow.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .core import _make_dense


def _raw_matrix(path: Path, *, label: str | None, group: str | None, layer: str | None):
    if path.suffix.lower() == ".csv":
        if layer is not None:
            raise ValueError("--layer applies only to AnnData .h5ad input.")
        frame = pd.read_csv(path)
        if frame.columns.has_duplicates:
            raise ValueError("CSV contains duplicate column names.")
        reserved = {"cell_id", "cell_type", "donor", "batch", "patient_id", "sample_id", "study_id", "tissue"}
        reserved.update(x for x in (label, group) if x)
        # Recognized non-expression QC metadata is not a gene.
        reserved.update({"n_counts", "n_genes", "pct_mito", "total_counts", "n_genes_by_counts"})
        genes = [c for c in frame.columns if c not in reserved and pd.api.types.is_numeric_dtype(frame[c])]
        if not genes:
            raise ValueError("No numeric expression columns found in CSV.")
        X = _make_dense(frame[genes].to_numpy(dtype=np.float32))
        metadata = frame.drop(columns=genes).copy()
        ids = frame["cell_id"].astype(str).to_numpy() if "cell_id" in frame else np.array([f"cell_{i}" for i in range(len(frame))])
        return X, np.asarray(genes, dtype=str), ids, metadata, None
    if path.suffix.lower() == ".h5ad":
        try:
            import anndata as ad
        except ImportError as exc:
            raise ImportError("Install the optional .h5ad dependencies: pip install -e '.[h5ad]'") from exc
        adata = ad.read_h5ad(path)
        if layer is not None and layer not in adata.layers:
            raise ValueError(f"Layer '{layer}' does not exist in .h5ad (available: {list(adata.layers)}).")
        X = _make_dense(adata.layers[layer] if layer else adata.X)
        genes = np.asarray(adata.var_names.astype(str))
        ids = np.asarray(adata.obs_names.astype(str))
        metadata = adata.obs.copy().reset_index(drop=True)
        return X, genes, ids, metadata, adata
    raise ValueError("QC supports only .csv and .h5ad")


def quality_control(
    input_path: str | Path,
    out: str | Path,
    *,
    label: str | None = None,
    group: str | None = None,
    layer: str | None = None,
    mito_prefix: str = "MT-",
    min_genes: int = 0,
    max_genes: int | None = None,
    min_counts: int = 0,
    max_mito_pct: float | None = None,
    min_cells_per_gene: int = 0,
) -> dict:
    """Summarize & optionally filter raw expression counts.

    Never use on normalized/log/scaled .X; the input must be raw, nonnegative
    UMI/read counts. The user must choose thresholds appropriate for the dataset.
    """
    if min_genes < 0 or min_counts < 0 or min_cells_per_gene < 0:
        raise ValueError("Minimum thresholds cannot be negative.")
    if max_genes is not None and max_genes < min_genes:
        raise ValueError("--max-genes cannot be smaller than --min-genes.")
    if max_mito_pct is not None and not (0 <= max_mito_pct <= 100):
        raise ValueError("--max-mito-pct must be between 0 and 100.")
    if not mito_prefix:
        raise ValueError("--mito-prefix cannot be empty.")
    path, output = Path(input_path), Path(out)
    X, genes, ids, metadata, _ = _raw_matrix(path, label=label, group=group, layer=layer)
    if len(X) == 0 or X.shape[1] == 0:
        raise ValueError("Input count matrix is empty.")
    if len(set(ids)) != len(ids) or len(set(genes)) != len(genes):
        raise ValueError("Cell IDs and gene names must be unique.")
    if np.any(X < 0):
        raise ValueError("QC requires raw nonnegative counts; negative values suggest scaled data.")
    if not np.allclose(X, np.round(X), rtol=0, atol=1e-5):
        raise ValueError("QC requires raw integer UMI/read counts; normalized data are not valid input.")
    if label and label not in metadata.columns:
        raise ValueError(f"Label column '{label}' not found in metadata.")
    if group and group not in metadata.columns:
        raise ValueError(f"Group column '{group}' not found in metadata.")
    n_counts = X.sum(axis=1, dtype=np.float64)
    n_genes = (X > 0).sum(axis=1)
    mito_mask = np.char.startswith(genes.astype(str), mito_prefix)
    mt_detected = int(mito_mask.sum())
    if max_mito_pct is not None and mt_detected == 0:
        raise ValueError(
            f"No mitochondrial genes match prefix '{mito_prefix}'. "
            "Check species/gene identifiers or omit --max-mito-pct."
        )
    mito_counts = X[:, mito_mask].sum(axis=1, dtype=np.float64) if mt_detected else np.zeros(len(X))
    mito_pct = np.divide(100 * mito_counts, n_counts, out=np.zeros(len(X)), where=n_counts > 0)
    # Never carry cells with zero coverage to modelling.
    keep_cells = (n_counts > 0) & (n_genes >= min_genes) & (n_counts >= min_counts)
    if max_genes is not None:
        keep_cells &= n_genes <= max_genes
    if max_mito_pct is not None:
        keep_cells &= mito_pct <= max_mito_pct
    if not keep_cells.any():
        raise ValueError("No cells pass the selected thresholds; loosen them after examining QC metrics.")
    keep_genes = (X[keep_cells] > 0).sum(axis=0) >= max(min_cells_per_gene, 1)
    if not keep_genes.any():
        raise ValueError("No genes pass the selected min-cells-per-gene threshold.")

    output.mkdir(parents=True, exist_ok=True)
    qc = pd.DataFrame({"cell_id": ids, "total_counts": n_counts, "detected_genes": n_genes,
                       "mito_pct": mito_pct if mt_detected else np.full(len(X), np.nan),
                       "pass_qc": keep_cells})
    for extra in (group, label):
        if extra and extra in metadata.columns:
            qc[extra] = metadata[extra].to_numpy()
    qc.to_csv(output / "cell_qc_metrics.csv", index=False)
    summary = {
        "source_file": str(path), "input_layer": layer or "X/CSV", "input_interpretation": "raw_counts",
        "cells_before": int(len(X)), "cells_after": int(keep_cells.sum()),
        "genes_before": int(len(genes)), "genes_after": int(keep_genes.sum()),
        "cells_filtered": int((~keep_cells).sum()), "mitochondrial_genes_found": mt_detected,
        "mitochondrial_qc_computed": bool(mt_detected),
        "settings": {"min_genes": min_genes, "max_genes": max_genes,
                     "min_counts": min_counts, "max_mito_pct": max_mito_pct,
                     "min_cells_per_gene": min_cells_per_gene, "mito_prefix": mito_prefix},
        "note": "QC thresholds are dataset dependent; mitochondrial fraction alone cannot certify cell quality."
    }
    (output / "qc_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, values, title in [
        (axes[0], n_counts, "Counts per cell"),
        (axes[1], n_genes, "Genes detected per cell"),
        (axes[2], mito_pct if mt_detected else [], "Mitochondrial counts (%)")
    ]:
        if len(values):
            ax.hist(values, bins=min(35, max(5, int(np.sqrt(len(values))))), color="#4477aa")
        else:
            ax.text(0.5, 0.5, "No matching genes", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        ax.set_ylabel("Cells")
    fig.suptitle("Raw count QC – BEFORE filtering", y=1.04)
    fig.tight_layout()
    fig.savefig(output / "qc_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    X_filtered = X[np.ix_(keep_cells, keep_genes)]
    out_genes = genes[keep_genes]
    if path.suffix.lower() == ".csv":
        filtered = metadata.loc[keep_cells].reset_index(drop=True).copy()
        if "cell_id" not in filtered:
            filtered.insert(0, "cell_id", ids[keep_cells])
        if set(map(str, out_genes)).intersection(filtered.columns):
            raise ValueError("Gene names overlap metadata column names.")
        values = pd.DataFrame(X_filtered.astype(np.int64), columns=out_genes)
        pd.concat([filtered, values], axis=1).to_csv(output / "filtered_counts.csv", index=False)
        summary["output_file"] = "filtered_counts.csv"
    else:
        import anndata as ad
        filtered_obs = metadata.loc[keep_cells].copy()
        filtered_obs.index = ids[keep_cells]
        filtered_adata = ad.AnnData(X=X_filtered.copy(), obs=filtered_obs,
                                   var=pd.DataFrame(index=out_genes))
        filtered_adata.write_h5ad(output / "filtered_counts.h5ad")
        summary["output_file"] = "filtered_counts.h5ad"
    (output / "qc_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
