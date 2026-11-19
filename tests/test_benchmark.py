import json
import numpy as np
import pandas as pd
import pytest
from cellscope_ml.benchmark import (_folds, _probability_brier, _probability_ece,
                                    _coverage_table, benchmark)
from cellscope_ml.core import make_synthetic_demo, predict


def test_brier_and_ece_perfect():
    classes = np.array(["A", "B"])
    y = np.array(["A", "B"])
    p = np.array([[1., 0.], [0., 1.]])
    assert _probability_brier(y, p, classes) == 0
    assert _probability_ece(y, p, classes) == 0
    assert _coverage_table(y, p, classes, [0.5, 1.0])["accepted_accuracy"].tolist() == [1., 1.]


def test_group_cv_no_overlap():
    y = np.tile(["A", "B", "C"] * 5, 6)
    groups = np.repeat([f"d{i}" for i in range(6)], 15)
    for tr, val in _folds(y, groups, folds=3, seed=42):
        assert set(groups[tr]).isdisjoint(set(groups[val]))
        assert set(y[tr]) == set(y[val]) == {"A", "B", "C"}


def test_benchmark_grouped_and_prediction(tmp_path):
    source = make_synthetic_demo(tmp_path / "synthetic.csv", seed=12)
    pd.read_csv(source).groupby(['donor', 'cell_type'], group_keys=False).head(10).to_csv(source, index=False)
    result = benchmark(source, tmp_path / "benchmark", label="cell_type", group="donor",
                       n_genes=25, folds=3, models=["logistic", "forest"])
    assert result["split_strategy"] == "group_holdout"
    assert set(result["train_groups"]).isdisjoint(set(result["test_groups"]))
    assert result["test_macro_f1"] > .9
    assert result["calibration"] == "sigmoid_cv_train_only"
    assert (tmp_path / "benchmark" / "model_comparison.csv").exists()
    assert (tmp_path / "benchmark" / "reliability.png").exists()
    assert (tmp_path / "benchmark" / "threshold_coverage.csv").exists()
    pred = predict(source, tmp_path / "benchmark" / "model.joblib", tmp_path / "pred.csv")
    assert len(pred) == 180
    assert pred.confidence.between(0,1).all()


def test_bad_grouped_cv_rejected():
    y = np.array(["A", "B"] * 12)
    groups = np.repeat(["d1", "d2"], 12)
    with pytest.raises(ValueError, match="Not enough TRAINING"):
        _folds(y, groups, folds=3, seed=0)


def test_benchmark_two_classes_no_calibration(tmp_path):
    rng = np.random.default_rng(100)
    rows = []
    for c in ["B", "T"]:
        for i in range(30):
            rows.append({"cell_id": f"{c}{i}", "cell_type": c,
                         "CD3D": float(rng.normal(4 if c == "T" else 0, 1)),
                         "MS4A1": float(rng.normal(4 if c == "B" else 0, 1)),
                         "LYZ": float(rng.normal(0, 1))})
    path = tmp_path / "in.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    r = benchmark(path, tmp_path / "out", n_genes=2, folds=2, models=["logistic"], calibration=False)
    assert r["n_classes"] == 2
    assert r["calibration"] == "none"
    assert r["test_macro_f1"] > .85
    assert json.loads((tmp_path / "out" / "metrics.json").read_text())["selected_model"] == "logistic"


def test_forest_feature_importance_saved(tmp_path):
    source = make_synthetic_demo(tmp_path / "synthetic.csv", seed=55)
    pd.read_csv(source).groupby(['donor', 'cell_type'], group_keys=False).head(10).to_csv(source, index=False)
    benchmark(source, tmp_path / "out", n_genes=10, folds=2, models=["forest"],
              calibration=False)
    ranking = pd.read_csv(tmp_path / "out" / "important_genes.csv")
    assert "importance" in ranking.columns
    assert "gene" in ranking.columns
    assert np.isclose(ranking.importance.sum(), 1)
    assert (tmp_path / "out" / "model_comparison.png").exists()
