"""v0.8 tests of forced/excluded predeclared gene-panel comparison."""
import json

import numpy as np
import pandas as pd
import pytest

from cellscope_ml.condition_shift import make_synthetic_shift
from cellscope_ml.ifn_ablation import ConstrainedGeneSelector, evaluate_ifn_ablation, ARMS


def test_selector_has_fixed_budget_and_obeys_predeclared_panel():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(40, 12))
    y = np.repeat(['A', 'B'], 20)
    for arm in ARMS:
        selector = ConstrainedGeneSelector((2, 3), 6, arm).fit(X, y)
        selected = set(np.flatnonzero(selector.get_support()))
        assert len(selected) == 6
        assert len(set((2, 3)) & selected) == (2 if arm == 'forced_ifn' else 0)
        assert selector.transform(X).shape == (40, 6)


def test_feature_selection_uses_training_only():
    rng = np.random.default_rng(3)
    train = rng.normal(size=(60, 10))
    y = np.repeat(['A', 'B'], 30)
    selector = ConstrainedGeneSelector((0, 1), 5, 'forced_ifn').fit(train, y)
    before = selector.get_support().copy()
    _ = selector.transform(rng.normal(size=(200, 10)) + 5000)
    np.testing.assert_array_equal(before, selector.get_support())


def test_complete_ifn_audit_with_heldout_donors(tmp_path):
    path = make_synthetic_shift(tmp_path / 'data.csv', n_donors=4,
                                cells_per_class_condition=5, seed=22)
    out = tmp_path / 'out'
    report = evaluate_ifn_ablation(path, out, folds=2, n_genes=6,
                                   calibration=False, seed=22)
    assert report['n_cells'] == 4 * 2 * 3 * 5
    assert report['n_donors'] == 4
    assert len(report['ifn_genes_present']) == 3
    sel = pd.read_csv(out / 'selected_genes_by_heldout_donor.csv')
    assert sel.groupby(['held_out_donor', 'arm']).size().eq(6).all()
    assert sel.groupby(['held_out_donor', 'arm']).predeclared_ifn_marker.sum().xs('forced_ifn', level='arm').eq(3).all()
    assert sel.groupby(['held_out_donor', 'arm']).predeclared_ifn_marker.sum().xs('excluded_ifn', level='arm').eq(0).all()
    preds = pd.read_csv(out / 'ifn_ablation_predictions.csv')
    assert len(preds) == report['n_cells'] * 2
    assert preds.groupby('cell_id').arm.nunique().eq(2).all()
    assert not preds[['cell_id', 'arm']].duplicated().any()
    audit = pd.read_csv(out / 'fold_audit.csv')
    assert audit.train_test_donor_disjoint.all()
    assert audit.n_train_stim.eq(0).all()
    probs = pd.read_csv(out / 'ifn_ablation_probabilities.csv')
    np.testing.assert_allclose(probs.filter(like='p::').sum(axis=1), 1, atol=1e-8)
    assert len(pd.read_csv(out / 'per_donor_condition_metrics.csv')) == 4 * 2 * 2
    assert json.loads((out / 'metrics.json').read_text())['n_genes_per_model'] == 6


def test_reject_impossible_gene_budget(tmp_path):
    path = make_synthetic_shift(tmp_path / 'data.csv', n_donors=4,
                                cells_per_class_condition=5, seed=22)
    with pytest.raises(ValueError, match='Choose n_genes'):
        evaluate_ifn_ablation(path, tmp_path / 'out', n_genes=3, folds=2)


def test_gene_budget_and_visualization(tmp_path):
    path = make_synthetic_shift(tmp_path / 'data.csv', n_donors=4,
                                cells_per_class_condition=5, seed=22)
    evaluate_ifn_ablation(path, tmp_path / 'report', folds=2, n_genes=6,
                          calibration=False, seed=22)
    assert (tmp_path / 'report' / 'ifn_ablation_per_donor.png').stat().st_size > 1000
