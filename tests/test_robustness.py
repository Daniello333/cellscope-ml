"""v0.7 robustness: same held-out donors, separate training conditions."""
import json

import numpy as np
import pandas as pd
import pytest

from cellscope_ml.condition_shift import make_synthetic_shift
from cellscope_ml.robustness import STRATEGIES, compare_strategies, _bootstrap_mean, _normalize_probabilities


def small_dataset(tmp_path):
    return make_synthetic_shift(tmp_path / 'synthetic.csv', n_donors=4,
                                cells_per_class_condition=6, seed=17)


def test_three_strategies_and_strict_donor_disjointness(tmp_path):
    path = small_dataset(tmp_path)
    out = tmp_path / 'results'
    report = compare_strategies(path, out, n_genes=6, folds=2,
                                calibration=False, seed=17)
    assert report['demo_data'] is True
    assert report['n_cells'] == 4 * 2 * 3 * 6
    assert set(report['strategies']) == set(STRATEGIES)
    assert report['ifn_markers_present_and_removed'] == ['IFI6', 'ISG15', 'MX1']
    audit = pd.read_csv(out / 'fold_audit.csv')
    assert len(audit) == 4 * 3
    assert audit.no_train_test_donor_overlap.all()
    assert set(audit.strategy) == set(STRATEGIES)
    for record in audit.itertuples(index=False):
        assert record.held_out_donor not in record.train_donors.split('|')
        assert record.train_conditions == ('ctrl|stim' if record.strategy == 'mixed_full' else 'ctrl')
        assert record.n_train == 3 * 3 * 6
        assert record.n_test == 2 * 3 * 6
        if record.strategy == 'mixed_full':
            assert record.n_train_ctrl > 0 and record.n_train_stim > 0
            assert record.n_train_ctrl + record.n_train_stim == record.n_train
        else:
            assert record.n_train_stim == 0
        assert record.n_ifn_features_removed == (3 if record.strategy == 'ctrl_no_ifn' else 0)
    preds = pd.read_csv(out / 'strategy_predictions.csv')
    probs = pd.read_csv(out / 'strategy_probabilities.csv')
    assert len(preds) == len(probs) == report['n_cells'] * 3
    assert not preds[['cell_id', 'strategy']].duplicated().any()
    assert preds.groupby('cell_id').strategy.nunique().eq(3).all()
    np.testing.assert_allclose(probs.filter(like='p::').sum(axis=1), 1, atol=1e-8)
    assert len(pd.read_csv(out / 'per_donor_strategy_condition_metrics.csv')) == 4 * 3 * 2
    assert len(pd.read_csv(out / 'paired_strategy_differences.csv')) == 4
    assert (out / 'strategy_shifts_by_donor.png').is_file()
    assert json.loads((out / 'metrics.json').read_text())['input_sha256'] == report['input_sha256']


def test_calibration_on_small_synthetic_data(tmp_path):
    path = small_dataset(tmp_path)
    report = compare_strategies(path, tmp_path / 'cal', n_genes=6, folds=2,
                                calibration=True, seed=17)
    assert report['calibration'] is True
    assert report['donor_mean_scores']['ctrl_full']['ctrl']['accuracy'] > .8


def test_reject_missing_stim_condition(tmp_path):
    path = small_dataset(tmp_path)
    frame = pd.read_csv(path)
    frame = frame.loc[frame.condition == 'ctrl']
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match='Both ctrl and stim'):
        compare_strategies(path, tmp_path / 'bad', folds=2)


def test_reject_stim_missing_for_one_donor(tmp_path):
    path = small_dataset(tmp_path)
    frame = pd.read_csv(path)
    frame = frame.loc[~((frame.donor == 'SYNTH_1') & (frame.condition == 'stim'))]
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match='Every donor needs'):
        compare_strategies(path, tmp_path / 'bad', folds=2)


def test_reject_missing_ifn_features(tmp_path):
    path = small_dataset(tmp_path)
    frame = pd.read_csv(path).drop(columns=['ISG15', 'IFI6', 'MX1'])
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match='No predeclared IFN genes'):
        compare_strategies(path, tmp_path / 'bad', folds=2)


def test_reject_duplicate_cell_ids(tmp_path):
    path = small_dataset(tmp_path)
    frame = pd.read_csv(path)
    frame.loc[1, 'cell_id'] = frame.loc[0, 'cell_id']
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match='Cell IDs must be unique'):
        compare_strategies(path, tmp_path / 'bad', folds=2)


def test_bootstrap_is_at_donor_level():
    arr = np.array([0.02, -0.01, 0.04, 0.03])
    out = _bootstrap_mean(arr, 123)
    assert np.isclose(out['mean'], .02)
    assert out['n_donors'] == 4
    assert out['ci95_percentile'][0] <= .02 <= out['ci95_percentile'][1]


def test_float32_probabilities_are_normalized_before_csv_export(tmp_path):
    # Simulates estimator probabilities whose single-precision sum is ~1.00000012.
    raw = np.array([[0.50000006, 0.50000006, 0.0],
                    [0.33333334, 0.33333334, 0.33333334]], dtype=np.float32)
    normalized = _normalize_probabilities(raw)
    assert normalized.dtype == np.float64
    assert np.allclose(normalized.sum(axis=1), 1.0, rtol=0, atol=1e-14)
    file = tmp_path / 'probabilities.csv'
    pd.DataFrame(normalized, columns=['p::A', 'p::B', 'p::C']).to_csv(file, index=False)
    readback = pd.read_csv(file)
    np.testing.assert_allclose(readback.filter(like='p::').sum(axis=1), 1.0,
                               rtol=0, atol=1e-12)


def test_export_selected_genes_coefficients_and_ifn_equivalence(tmp_path):
    path = small_dataset(tmp_path)
    out = tmp_path / 'v08'
    report = compare_strategies(path, out, n_genes=6, folds=2,
                                calibration=False, seed=17)
    assert report['version'] == '0.8.0'
    sel = pd.read_csv(out / 'selected_genes_by_heldout_donor.csv')
    assert sel.groupby(['held_out_donor','strategy']).size().eq(6).all()
    freq = pd.read_csv(out / 'gene_selection_stability.csv')
    assert freq.selection_frequency.between(0, 1).all()
    assert (out / 'logistic_coefficients_by_heldout_donor.csv').exists()
    audit = pd.read_csv(out / 'ifn_selection_and_equivalence_audit.csv')
    assert len(audit) == 4
    assert audit.prediction_disagreements_A_B.ge(0).all()
    assert audit.max_absolute_probability_difference_A_B.ge(0).all()
