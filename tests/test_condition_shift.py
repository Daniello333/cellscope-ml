import json
from pathlib import Path

import pandas as pd
import pytest

from cellscope_ml.condition_shift import evaluate_condition_shift, make_synthetic_shift
from cellscope_ml.kang import _select_cells


def test_condition_sampling_separate_donor_and_condition():
    frame = pd.DataFrame([{'replicate': donor, 'label': condition, 'cell_type': 'B cells'}
                          for donor in range(4) for condition in ('ctrl', 'stim') for _ in range(11)])
    chosen = _select_cells(frame, condition='all', cell_types=('B cells',), max_per_donor=3, seed=42)
    selected = frame.iloc[chosen]
    assert len(selected) == 4 * 2 * 3
    assert (selected.groupby(['replicate', 'label']).size() == 3).all()


def test_shift_rejects_single_condition(tmp_path):
    source = make_synthetic_shift(tmp_path / 's.csv')
    df = pd.read_csv(source)
    df[df.condition == 'ctrl'].to_csv(source, index=False)
    with pytest.raises(ValueError, match='both ctrl and stim'):
        evaluate_condition_shift(source, tmp_path / 'output', folds=2, calibration=False)


def test_shift_end_to_end_smoke(tmp_path):
    source = make_synthetic_shift(tmp_path / 's.csv', n_donors=4, cells_per_class_condition=4)
    out = tmp_path / 'out'
    metrics = evaluate_condition_shift(source, out, n_genes=6, folds=2, calibration=False)
    assert metrics['n_donors'] == 4
    assert metrics['n_cells'] == 4 * 2 * 3 * 4
    a = pd.read_csv(out / 'condition_predictions.csv')
    assert len(a) == metrics['n_cells']
    assert a.cell_id.is_unique
    assert a.groupby(['donor', 'condition']).size().eq(12).all()
    paired = pd.read_csv(out / 'paired_donor_differences.csv')
    assert len(paired) == 4
    assert 'delta_macro_f1_fixed_classes_stim_minus_ctrl' in paired
    assert len(pd.read_csv(out / 'per_celltype_recall.csv')) == 4 * 2 * 3
    assert (out / 'condition_shift_per_donor.png').stat().st_size > 1000
    assert (out / 'exploratory_interferon_markers.csv').is_file()
    assert json.loads((out / 'metrics.json').read_text())['n_donors'] == 4


def test_shift_fails_when_donor_has_no_stim(tmp_path):
    source = make_synthetic_shift(tmp_path / 's.csv')
    df = pd.read_csv(source)
    df = df[~((df.donor == 'SYNTH_1') & (df.condition == 'stim'))]
    df.to_csv(source, index=False)
    with pytest.raises(ValueError, match='Every donor'):
        evaluate_condition_shift(source, tmp_path / 'out', folds=2, calibration=False)
