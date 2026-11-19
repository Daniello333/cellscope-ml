import json
import numpy as np
import pandas as pd
import pytest

from test_external_validation import generated_csvs
from cellscope_ml.unknown_detection import evaluate_unknown_types, _normalize_probabilities


def test_novelty_evaluation_all_cells_and_group_disjointness(tmp_path):
    train, external = generated_csvs(tmp_path)
    report = evaluate_unknown_types(train, external, tmp_path/'res', folds=2, n_genes=12)
    assert report['external_n_cells'] == 45
    assert report['external_known_cells'] == 36
    assert report['external_unknown_cells'] == 9
    audit=pd.read_csv(tmp_path/'res'/'fold_audit.csv')
    assert len(audit)==2 and audit.donor_disjoint.all()
    for rec in audit.itertuples():
        assert set(rec.train_donors.split('|')).isdisjoint(rec.validation_donors.split('|'))
    df=pd.read_csv(tmp_path/'res'/'all_cells_predictions.csv')
    assert len(df)==45 and df.cell_id.nunique()==45
    assert df.is_known_for_evaluation_only.sum()==36
    for method in ('msp','entropy','prototype_distance'):
        assert f'{method}_prediction' in df
        assert report['detectors'][method]['threshold_origin']=='Kang grouped known-only OOF'
    probs=pd.read_csv(tmp_path/'res'/'all_cells_probabilities.csv')
    np.testing.assert_allclose(probs.filter(like='p::').sum(axis=1),1,atol=1e-10)


def test_external_labels_cannot_change_frozen_thresholds_predictions_or_features(tmp_path):
    train,external=generated_csvs(tmp_path)
    first=evaluate_unknown_types(train,external,tmp_path/'a',n_genes=12,folds=2)
    data=pd.read_csv(external)
    data['cell_type']=data['cell_type'].map(lambda x: 'CD8 T cells' if x in ['B cells','CD4 T cells'] else x)
    # Retain all target labels in the output to support per-class benchmark validation.
    data=pd.read_csv(external)
    data['cell_type']=data['cell_type'].iloc[::-1].to_numpy()
    renamed=tmp_path/'relabeled.csv';data.to_csv(renamed,index=False)
    second=evaluate_unknown_types(train,renamed,tmp_path/'b',n_genes=12,folds=2)
    assert first['best_params']==second['best_params']
    assert first['thresholds_from_training_only']==second['thresholds_from_training_only']
    a=pd.read_csv(tmp_path/'a'/'all_cells_predictions.csv')
    b=pd.read_csv(tmp_path/'b'/'all_cells_predictions.csv')
    for col in ('closed_set_prediction','msp_prediction','entropy_prediction','prototype_distance_prediction'):
        assert a[col].tolist()==b[col].tolist()
    assert pd.read_csv(tmp_path/'a'/'selected_training_genes.csv').equals(pd.read_csv(tmp_path/'b'/'selected_training_genes.csv'))


def test_unknown_detector_handles_invalid_inputs(tmp_path):
    train,external=generated_csvs(tmp_path)
    with pytest.raises(ValueError, match='known_retention'):
        evaluate_unknown_types(train,external,tmp_path/'bad',folds=2,n_genes=12,known_retention=1)
    data=pd.read_csv(external)
    data=data.loc[data.cell_type!='CD8 T cells']
    same=tmp_path/'onlyknown.csv';data.to_csv(same,index=False)
    with pytest.raises(ValueError, match='both known and unknown'):
        evaluate_unknown_types(train,same,tmp_path/'bad2',folds=2,n_genes=12)


def test_prob_normalization_rejects_invalid():
    np.testing.assert_allclose(_normalize_probabilities(np.array([[2,1]],dtype=float)).sum(axis=1),1)
    with pytest.raises(ValueError):
        _normalize_probabilities(np.array([[0,0]],dtype=float))
