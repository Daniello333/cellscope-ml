import csv
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from cellscope_ml.feature_selection import NonconstantKBest
from cellscope_ml.studio import (
    _export_portable, fit_portable, model_from_json, model_to_json,
    predict_portable, read_csv_bytes, read_uploaded, report_predictions,
    results_zip, validate_model,
)


def demo_data():
    root = Path(__file__).resolve().parents[1]
    return read_csv_bytes((root/'src/cellscope_ml/data/demo_train.csv').read_bytes())


def test_group_disjoint_and_fit_portable():
    data = demo_data()
    model, report, holdout = fit_portable(data, n_genes=10)
    assert report['split_strategy'] == 'donor_disjoint_holdout'
    assert not set(report['train_groups']) & set(report['holdout_groups'])
    assert report['n_train'] + report['n_holdout'] == len(data.cell_ids)
    assert report['holdout_accuracy'] > 0.95
    assert len(model['selected_genes']) == 10
    assert len(holdout) == report['n_holdout']


def test_portable_matches_sklearn_multiclass():
    rng = np.random.default_rng(18)
    X = rng.normal(size=(120, 9))
    y = np.repeat(['B', 'T', 'NK'], 40)
    X[y == 'T', 2] += 5
    X[y == 'NK', 4] += 5
    pipe = Pipeline([('select', NonconstantKBest(k=5)), ('scale', StandardScaler()),
                     ('classify', LogisticRegression(max_iter=3000))]).fit(X, y)
    portable = _export_portable(pipe, [f'G{i}' for i in range(9)], {})
    data = read_csv_bytes(pd.DataFrame({'cell_id': [f'c{i}' for i in range(len(X))],
                        **{f'G{i}': X[:, i]+10 for i in range(9)}}).to_csv(index=False).encode())
    # Preprocess matches exactly when selecting the original synthetic matrix values.
    data.expression = X.copy()
    predicted = predict_portable(portable, data)
    desired = pipe.predict_proba(X)
    cols = [f'p::{x}' for x in pipe.classes_]
    np.testing.assert_allclose(predicted[cols].to_numpy(), desired, atol=1e-13)


def test_portable_matches_binary():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(100, 5))
    y = np.array(['A']*50 + ['B']*50)
    pipe = Pipeline([('select', NonconstantKBest(k=4)), ('scale', StandardScaler()),
                     ('classify', LogisticRegression())]).fit(X, y)
    portable = _export_portable(pipe, [f'F{i}' for i in range(5)], {})
    data = read_csv_bytes(pd.DataFrame({'cell_id':[f'x{i}' for i in range(100)],
         **{f'F{i}': X[:,i]+5 for i in range(5)}}).to_csv(index=False).encode())
    data.expression = X.copy()
    result = predict_portable(portable, data)
    np.testing.assert_allclose(result[[f'p::{c}' for c in pipe.classes_]], pipe.predict_proba(X), atol=1e-13)


def test_serialization_round_trip_and_column_order():
    data = demo_data()
    model, _, _ = fit_portable(data, n_genes=12)
    encoded = model_to_json(model)
    restored = model_from_json(encoded)
    orig = predict_portable(restored, data)
    frame = pd.DataFrame(data.expression, columns=data.genes)
    frame.insert(0, 'cell_id', data.cell_ids)
    columns = ['cell_id'] + list(reversed(data.genes))
    shuffled = read_csv_bytes(frame[columns].to_csv(index=False).encode())
    shuffled_pred = predict_portable(restored, shuffled)
    pd.testing.assert_frame_equal(orig, shuffled_pred, check_exact=False, atol=1e-13, rtol=1e-13)


def test_missing_genes_rejected():
    data = demo_data()
    model, _, _ = fit_portable(data, n_genes=10)
    missing = set(model['selected_genes'])
    frame = pd.DataFrame(data.expression,columns=data.genes).drop(columns=[next(iter(missing))])
    frame['cell_id'] = data.cell_ids
    loaded = read_csv_bytes(frame.to_csv(index=False).encode())
    with pytest.raises(ValueError, match='brakuje wymaganych genów|brakuje'):
        predict_portable(model, loaded)


def test_csv_duplicate_gene_header_rejected():
    with pytest.raises(ValueError, match='zduplikowane'):
        read_csv_bytes(b'cell_id,CD3D,CD3D\nc1,4,5\n')


def test_duplicate_cell_ids_rejected():
    with pytest.raises(ValueError, match='unikalne'):
        read_csv_bytes(b'cell_id,CD3D\nc1,1\nc1,2\n')


def test_processed_negative_rejected():
    with pytest.raises(ValueError, match='ujemne'):
        read_csv_bytes(b'cell_id,CD3D\nc1,-1\nc2,2\n')


def test_counts_full_transcriptome_denominator_and_required_genes():
    frame = pd.DataFrame({'cell_id':['c1','c2'],'G1':[2,4], 'G2':[8,6], 'G3':[10,20]})
    data = read_csv_bytes(frame.to_csv(index=False).encode(),mode='counts',required_genes=['G2'],full_transcriptome=True)
    np.testing.assert_allclose(data.expression.ravel(), np.log1p([8/20*10000,6/30*10000]))
    assert data.genes == ['G2']
    with pytest.raises(ValueError, match='total_counts'):
        read_csv_bytes(frame.to_csv(index=False).encode(),mode='counts')


def test_counts_total_counts_can_normalise_partial_panel():
    frame = pd.DataFrame({'cell_id':['a'], 'G1':[2], 'total_counts':[20]})
    data = read_csv_bytes(frame.to_csv(index=False).encode(),mode='counts')
    np.testing.assert_allclose(data.expression.ravel(), np.log1p([2/20*10000]))
    frame.loc[0,'total_counts']=1
    with pytest.raises(ValueError, match='UMI'):
        read_csv_bytes(frame.to_csv(index=False).encode(),mode='counts')


def test_invalid_portable_json_rejected():
    with pytest.raises(ValueError, match='Nieobsługiwany'):
        model_from_json(b'{"format":"malicious","cmd":"os.system"}')
    data = demo_data()
    model, _, _ = fit_portable(data,n_genes=5)
    model['scaler_scale'][0] = 0
    with pytest.raises(ValueError, match='numeryczne'):
        validate_model(model)


def test_closed_set_report_and_zip():
    data = demo_data()
    model, _, _ = fit_portable(data,n_genes=10)
    pred = predict_portable(model, data)
    ref = data.metadata.cell_type.astype(str).to_list()
    ref[0]='novel'
    report = report_predictions(pred,known_labels=model['classes'],reference=ref)
    assert report['known_evaluated']==len(pred)-1
    assert report['unseen_reference_excluded']==1
    z=__import__('zipfile').ZipFile(io.BytesIO(results_zip(pred, report, model)))
    assert {'predictions.csv','summary.json','REPORT.md','confidence_histogram.png','selected_genes.csv'} <= set(z.namelist())


def test_demo_query_and_training_model_roundtrip():
    root=Path(__file__).resolve().parents[1]
    train=demo_data()
    model,_,_=fit_portable(train,n_genes=30)
    query = read_uploaded((root/'examples/demo_query.csv').read_bytes(),'demo_query.csv',required_genes=model['selected_genes'])
    result=predict_portable(model_from_json(model_to_json(model)),query)
    assert len(result)==75
    assert result.confidence.between(0,1).all()
    assert np.allclose(result.filter(like='p::').sum(axis=1),1,atol=1e-12)


def test_numeric_looking_cell_ids_preserved():
    d = read_csv_bytes(b'cell_id,donor,cell_type,CD3D\n0001,001,T,2\n0002,002,B,3\n')
    assert d.cell_ids == ['0001', '0002']
    assert d.metadata.donor.tolist() == ['001','002']

def test_cluster_numeric_metadata_does_not_leak_into_gene_matrix():
    d = read_csv_bytes(b'cell_id,leiden,CD3D,CD79A\na,3,1,2\nb,4,2,3\n')
    assert d.genes == ['CD3D','CD79A']
