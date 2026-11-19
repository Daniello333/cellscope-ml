import numpy as np
import pandas as pd
import pytest

from cellscope_ml.core import make_synthetic_demo, train, predict, split_data, scale_counts


def test_group_split_never_mixes_donors():
    y = np.array(["A", "B"] * 36)
    groups = np.repeat([f"d{i}" for i in range(6)], 12)
    tr, te = split_data(y, groups)
    assert set(groups[tr]).isdisjoint(set(groups[te]))
    assert set(y[tr]) == {"A", "B"}


def test_normalize_counts():
    x = scale_counts(np.array([[5., 5.], [3., 1.]], dtype=np.float32), "counts")
    assert np.allclose(np.expm1(x).sum(axis=1), [10000., 10000.], atol=0.01)
    with pytest.raises(ValueError):
        scale_counts(np.array([[-1., 2.]]), "counts")


def test_train_and_predict_reordered_columns(tmp_path):
    csv = make_synthetic_demo(tmp_path / "demo.csv")
    result = train(csv, tmp_path / "results", group="donor")
    assert result["split_strategy"] == "group_holdout"
    assert set(result["train_groups"]).isdisjoint(result["test_groups"])
    assert result["test_macro_f1"] > 0.95  # specifically an artificial easy dataset
    frame = pd.read_csv(csv).head(6)
    inp1 = tmp_path / "input1.csv"
    inp2 = tmp_path / "input2.csv"
    frame.to_csv(inp1, index=False)
    # Group and labels may be absent in an inference-only input.
    genes = [c for c in frame.columns if c not in ["cell_id", "donor", "cell_type"]]
    frame[["cell_id", *genes[::-1]]].to_csv(inp2, index=False)
    model_path = tmp_path / "results" / "model.joblib"
    pred1 = predict(inp1, model_path, tmp_path / "p1.csv")
    pred2 = predict(inp2, model_path, tmp_path / "p2.csv")
    assert pred1.predicted_cell_type.tolist() == pred2.predicted_cell_type.tolist()
    assert np.allclose(pred1.confidence, pred2.confidence)
    assert (tmp_path / "results" / "important_genes.csv").exists()
    assert (tmp_path / "results" / "confusion_matrix.png").exists()


def test_missing_genes_fail(tmp_path):
    csv = make_synthetic_demo(tmp_path / "demo.csv")
    train(csv, tmp_path / "result", group="donor")
    frame = pd.read_csv(csv).drop(columns=["MS4A1"])
    frame.to_csv(tmp_path / "missing.csv", index=False)
    with pytest.raises(ValueError, match="missing"):
        predict(tmp_path / "missing.csv", tmp_path / "result" / "model.joblib", tmp_path / "p.csv")
