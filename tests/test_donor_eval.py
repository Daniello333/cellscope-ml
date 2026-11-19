import json

import numpy as np
import pandas as pd
import pytest

from cellscope_ml.core import make_synthetic_demo
from cellscope_ml.donor_eval import donor_eval
from cellscope_ml.cli import main


def test_leave_one_donor_out_correctness_and_outputs(tmp_path):
    source = make_synthetic_demo(tmp_path / 'source.csv', seed=7)
    result = donor_eval(source, tmp_path / 'out', folds=3, models=('logistic',), n_genes=15)
    preds = pd.read_csv(tmp_path / 'out' / 'donor_predictions.csv')
    donors = pd.read_csv(source).set_index('cell_id')['donor']
    assert len(preds) == 720
    assert preds.cell_id.is_unique
    assert (preds.apply(lambda r: r['held_out_donor'] == donors.loc[r['cell_id']], axis=1)).all()
    assert set(preds.held_out_donor) == {f'donor{x}' for x in range(1, 7)}
    assert result['n_donors'] == 6
    assert result['n_unseen_type_test_cells'] == 0
    assert result['mean_donor_known_macro_f1'] > .9
    assert set(preds.status) <= {'accepted', 'uncertain'}
    assert len(pd.read_csv(tmp_path / 'out' / 'per_donor_metrics.csv')) == 6
    assert (tmp_path / 'out' / 'donor_macro_f1.png').exists()
    assert (tmp_path / 'out' / 'donor_coverage.png').exists()
    assert result == json.loads((tmp_path / 'out' / 'metrics.json').read_text())


def test_donor_required(tmp_path):
    source = make_synthetic_demo(tmp_path / 'source.csv')
    df = pd.read_csv(source).drop(columns=['donor'])
    df.to_csv(tmp_path / 'missing.csv', index=False)
    with pytest.raises(ValueError, match="Column 'donor' not found"):
        donor_eval(tmp_path / 'missing.csv', tmp_path / 'out')


def test_too_few_donors(tmp_path):
    source = make_synthetic_demo(tmp_path / 'source.csv')
    df = pd.read_csv(source).query('donor in ["donor1", "donor2", "donor3"]')
    df.to_csv(tmp_path / 'few.csv', index=False)
    with pytest.raises(ValueError, match='Need >= 4 independent donors'):
        donor_eval(tmp_path / 'few.csv', tmp_path / 'out')


def test_invalid_threshold_and_groups(tmp_path):
    path = make_synthetic_demo(tmp_path / 's.csv')
    with pytest.raises(ValueError, match='threshold'):
        donor_eval(path, tmp_path / 'o', threshold=1.1)
    with pytest.raises(ValueError, match='separate'):
        donor_eval(path, tmp_path / 'o', label='donor', group='donor')


def test_demo_cli(tmp_path):
    main(['donor-eval', '--demo', '--out', str(tmp_path / 'cli'), '--folds', '2', '--no-calibration'])
    assert (tmp_path / 'cli' / 'metrics.json').exists()
    assert (tmp_path / 'cli' / 'synthetic_six_donors.csv').exists()


def test_donor_unique_type_marked_unmodelled(tmp_path):
    source = make_synthetic_demo(tmp_path / 'source.csv', seed=10)
    frame = pd.read_csv(source).groupby(['donor','cell_type'], group_keys=False).head(8)
    # A class confined to donor6 must not be silently treated as generalizable.
    singleton = frame.query('donor == "donor6" and cell_type == "B_cell"').copy()
    singleton['cell_type'] = 'Donor6_only_type'
    frame = pd.concat([frame, singleton.assign(cell_id=lambda d: d.cell_id + '_unique')], ignore_index=True)
    frame.to_csv(tmp_path / 'rare.csv', index=False)
    result = donor_eval(tmp_path / 'rare.csv', tmp_path / 'out', folds=2,
                        models=('logistic',), n_genes=10, calibration=False)
    assert result['n_unseen_type_test_cells'] == len(singleton)
    per_donor = pd.read_csv(tmp_path / 'out' / 'per_donor_metrics.csv')
    # Type not present in >=2 training donors is excluded when donor6 is in train.
    assert (per_donor.query('held_out_donor != "donor6"').excluded_train_cells_n > 0).all()
    row = per_donor.query('held_out_donor == "donor6"').iloc[0]
    assert row.unseen_type_test_n == len(singleton)
