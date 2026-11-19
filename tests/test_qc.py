import json

import numpy as np
import pandas as pd
import pytest

from cellscope_ml.qc import quality_control


def _counts(tmp_path):
    data = pd.DataFrame({
        "cell_id": ["a", "b", "c", "d"],
        "donor": ["d1", "d1", "d2", "d2"],
        "cell_type": ["T", "B", "T", "B"],
        "MT-ND1": [2, 40, 0, 0],
        "CD3D": [40, 10, 0, 0],
        "MS4A1": [3, 5, 0, 0],
        "LYZ": [5, 45, 0, 1],
    })
    source = tmp_path / "cells.csv"
    data.to_csv(source, index=False)
    return source


def test_qc_filters_cells_and_preserves_metadata(tmp_path):
    source = _counts(tmp_path)
    report = quality_control(source, tmp_path / "qc", label="cell_type", group="donor",
                             min_genes=2, max_mito_pct=20, min_cells_per_gene=1)
    assert report["cells_before"] == 4
    assert report["cells_after"] == 1
    assert report["genes_after"] == 4
    assert report["mitochondrial_genes_found"] == 1
    df = pd.read_csv(tmp_path / "qc" / "filtered_counts.csv")
    assert df["cell_id"].tolist() == ["a"]
    assert "donor" in df.columns and "cell_type" in df.columns
    metrics = pd.read_csv(tmp_path / "qc" / "cell_qc_metrics.csv")
    assert metrics.loc[metrics.cell_id == "b", "pass_qc"].eq(False).all()
    assert (tmp_path / "qc" / "qc_distributions.png").exists()
    assert json.loads((tmp_path / "qc" / "qc_summary.json").read_text())["cells_filtered"] == 3


def test_qc_rejects_scaled_and_no_mito_genes(tmp_path):
    source = _counts(tmp_path)
    data = pd.read_csv(source)
    data.loc[0, "CD3D"] = -1.0
    data.to_csv(source, index=False)
    with pytest.raises(ValueError, match="raw nonnegative"):
        quality_control(source, tmp_path / "bad")
    data["CD3D"] = data["CD3D"].astype(float)
    data.loc[0, "CD3D"] = 2.5
    data.to_csv(source, index=False)
    with pytest.raises(ValueError, match="integer"):
        quality_control(source, tmp_path / "bad")
    data.loc[0, "CD3D"] = 2
    data.to_csv(source, index=False)
    with pytest.raises(ValueError, match="No mitochondrial"):
        quality_control(source, tmp_path / "bad", mito_prefix="NOT_MITO-", max_mito_pct=20)


def test_qc_zero_and_min_cells(tmp_path):
    source = _counts(tmp_path)
    result = quality_control(source, tmp_path / "qc", min_genes=1, min_cells_per_gene=2)
    assert result["cells_after"] == 3
    out = pd.read_csv(tmp_path / "qc" / "filtered_counts.csv")
    assert "MT-ND1" in out and "LYZ" in out
    assert "CD3D" in out  # two cells express it


def test_qc_layer_disallowed_for_csv(tmp_path):
    source = _counts(tmp_path)
    with pytest.raises(ValueError, match="only"):
        quality_control(source, tmp_path / "qc", layer="counts")
