"""Tests are entirely offline; no human biological data shipped in repository."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cellscope_ml.kang import (
    _select_cells, _qc_normalize_rows, _find_marker_indices, prepare_kang_adata,
    audit_kang_results, download_kang
)


class FakeAnnData:
    def __init__(self, matrix, obs, names):
        self.X = matrix
        self.obs = obs
        self.var_names = pd.Index(names)
        self.obs_names = pd.Index([f'cell_{i}' for i in range(len(obs))])
        self.layers = {}


def test_scoping_and_reproducible_donor_sampling():
    obs = pd.DataFrame({
        'replicate': ['a'] * 5 + ['b'] * 5 + ['c'] * 5 + ['d'] * 5,
        'label': ['ctrl', 'ctrl', 'ctrl', 'stim', 'ctrl'] * 4,
        'cell_type': ['B cells', 'CD4 T cells', 'B cells', 'NK cells', 'other'] * 4})
    ix = _select_cells(obs, condition='ctrl', cell_types=('B cells', 'CD4 T cells'),
                       max_per_donor=2, seed=8)
    ix2 = _select_cells(obs, condition='ctrl', cell_types=('B cells', 'CD4 T cells'),
                        max_per_donor=2, seed=8)
    assert len(ix) == 8
    assert np.array_equal(ix, ix2)
    assert set(obs.iloc[ix].label) == {'ctrl'}
    assert set(obs.iloc[ix].cell_type) <= {'B cells', 'CD4 T cells'}


def test_raw_counts_full_library_normalization_dense_sparse():
    # Total should be 100 UMI including unselected gene, not 10.
    block = np.array([[10, 90, 0], [0, 30, 70]], dtype=np.float32)
    expected = np.log1p(10000 * 10 / 100)
    for mat in (block, sparse.csr_matrix(block)):
        x, total, detected, mito = _qc_normalize_rows(mat, np.array([0, 2]), np.array([1]))
        assert x.shape == (2, 2)
        assert np.isclose(x[0, 0], expected)
        assert np.array_equal(total, [100, 100])
        assert np.array_equal(detected, [2, 2])
        assert np.allclose(mito, [90, 30])


def test_preprocessed_non_counts_rejected():
    with pytest.raises(ValueError, match='RAW nonnegative integer'):
        _qc_normalize_rows(np.array([[0, .4, 2]]), np.array([0, 1]), np.array([]))
    with pytest.raises(ValueError, match='RAW nonnegative integer'):
        _qc_normalize_rows(sparse.csr_matrix([[-1, 2]]), np.array([0, 1]), np.array([]))


def make_fake():
    names = ['MS4A1', 'CD79A', 'CD3D', 'CD3E', 'CD4', 'LYZ', 'FCN1', 'NKG7',
             'GNLY', 'GZMB', 'CCR7', 'IL7R', 'CXCR4', 'CD74', 'CD14', 'TYROBP',
             'STAT1', 'IFIT1', 'ISG15', 'MX1', 'MT-CO1', 'RPLP0', 'ACTB', 'B2M']
    # Four donors, four cell types, 3 cells per class/donor, plus a stim cell.
    types = ['B cells', 'CD4 T cells', 'CD14+ Monocytes', 'NK cells']
    rng = np.random.default_rng(18)
    obs_rows, X = [], []
    for donor in ['a', 'b', 'c', 'd']:
        for typ in types:
            for j in range(3):
                obs_rows.append({'replicate': donor, 'label': 'ctrl', 'cell_type': typ})
                x = rng.poisson(5, size=len(names)).astype(np.float32)
                # Realistic-ish signal but testing functionality not predictive performance
                x[names.index({'B cells': 'MS4A1', 'CD4 T cells': 'CD3D',
                               'CD14+ Monocytes': 'LYZ', 'NK cells': 'NKG7'}[typ])] += 20
                X.append(x)
    obs_rows.append({'replicate': 'a', 'label': 'stim', 'cell_type': 'B cells'})
    X.append(np.ones(len(names), dtype=np.float32))
    return FakeAnnData(np.asarray(X), pd.DataFrame(obs_rows), names)


def test_prepare_outputs_and_no_numeric_metadata_leakage(tmp_path):
    data = make_fake()
    r = prepare_kang_adata(data, tmp_path, max_per_donor=100, min_genes=2,
                           min_markers=20, max_mito_pct=100)
    assert r['n_donors'] == 4
    assert r['cells_after_qc'] == 48
    csv = pd.read_csv(tmp_path / 'kang_prepared.csv')
    assert set(csv.condition) == {'ctrl'}
    assert csv.cell_id.is_unique
    assert len(csv) == 48
    assert 'MS4A1' in csv.columns and 'LYZ' in csv.columns
    # Unit test: normalization uses full 24-gene denominator, not marker-only sum.
    first = csv.loc[0]
    idx = int(first.cell_id.replace('cell_', ''))
    expected = np.log1p(data.X[idx, 0] / data.X[idx].sum() * 10000.0)
    assert np.isclose(first.MS4A1, expected, atol=1e-5)
    assert json.loads((tmp_path / 'manifest.json').read_text())['condition'] == 'ctrl'
    assert len(pd.read_csv(tmp_path / 'qc_per_cell.csv')) == 48


def test_audit_matches_exported_prediction_metadata(tmp_path):
    source = pd.DataFrame({'cell_id': ['x1','x2','x3','x4'],
                           'donor': ['d1','d1','d2','d2'],
                           'cell_type': ['B','T','B','T'],
                           'condition': ['ctrl']*4})
    source_path = tmp_path / 'prepared.csv'
    source.to_csv(source_path, index=False)
    result_dir = tmp_path / 'results'
    result_dir.mkdir()
    preds = pd.DataFrame({'cell_id': source.cell_id, 'held_out_donor': source.donor,
                          'truth': source.cell_type, 'prediction': ['B','T','T','T'],
                          'status': ['accepted']*4, 'true_type_known_in_training': [True]*4})
    preds.to_csv(result_dir / 'donor_predictions.csv', index=False)
    out = audit_kang_results(source_path, result_dir, tmp_path / 'audit')
    assert out['pooled_accuracy'] == .75
    assert out['verified_n_donors'] == 2
    assert (tmp_path / 'audit' / 'per_donor_celltype_recall.csv').is_file()
    preds.loc[0, 'held_out_donor'] = 'wrong'
    preds.to_csv(result_dir / 'donor_predictions.csv', index=False)
    with pytest.raises(ValueError, match='Held-out donor'):
        audit_kang_results(source_path, result_dir, tmp_path / 'bad')


def test_cache_download_does_not_access_network(tmp_path):
    existing = tmp_path / 'kang.h5ad'
    existing.write_bytes(b'already cached')
    assert download_kang(existing) == existing
