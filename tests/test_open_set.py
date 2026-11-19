import json
import numpy as np
import pandas as pd
import pytest
from test_external_validation import generated_csvs
from cellscope_ml.open_set import (evaluate_open_set, ALL_METHODS,
                                   derive_thresholds, rejected_by_threshold,
                                   fit_novelty_reference, score_novelty)

@pytest.fixture
def sample(tmp_path):
    return generated_csvs(tmp_path)


def test_five_methods_test_same_external_cells_and_no_donor_overlap(tmp_path, sample):
    tr, ex = sample
    result = evaluate_open_set(tr, ex, tmp_path/'results', n_genes=12, folds=2,
                               neighbors=5)
    assert result['external_n_cells']==45
    assert set(result['detectors'])==set(ALL_METHODS)
    preds = pd.read_csv(tmp_path/'results'/'all_cells_predictions.csv')
    assert len(preds)==45 and preds.cell_id.nunique()==45
    assert all(f'{m}_novelty_score' in preds for m in ALL_METHODS)
    audit=pd.read_csv(tmp_path/'results'/'fold_audit.csv')
    assert len(audit)==2 and audit.donor_disjoint.all()
    assert all(np.isfinite(preds[m+'_novelty_score']).all() for m in ALL_METHODS)
    probs=pd.read_csv(tmp_path/'results'/'all_cells_probabilities.csv')
    np.testing.assert_allclose(probs.filter(like='p::').sum(axis=1),1,atol=1e-9)
    assert (tmp_path/'results'/'rejection_by_lineage_group.csv').exists()
    for m in ALL_METHODS:
        r=result['detectors'][m]
        assert 0 <= r['known_retention'] <= 1
        assert 0 <= r['unknown_auroc'] <= 1
        assert np.isclose(r['known_retention']+r['known_reject_rate'],1)
        assert np.isclose(r['unknown_rejection_recall']+r['unknown_false_accept_rate'],1)


def test_external_labels_cannot_affect_thresholds_or_predicted_cells(tmp_path, sample):
    tr, ex=sample
    a=evaluate_open_set(tr,ex,tmp_path/'a',n_genes=12,folds=2,neighbors=4)
    df=pd.read_csv(ex)
    df['cell_type']=df.cell_type.iloc[::-1].to_numpy()
    ex2=tmp_path/'external_relabeled.csv'
    df.to_csv(ex2,index=False)
    b=evaluate_open_set(tr,ex2,tmp_path/'b',n_genes=12,folds=2,neighbors=4)
    assert a['thresholds_training_only']==b['thresholds_training_only']
    assert a['best_params']==b['best_params']
    pa=pd.read_csv(tmp_path/'a'/'all_cells_predictions.csv')
    pb=pd.read_csv(tmp_path/'b'/'all_cells_predictions.csv')
    for col in ['closed_set_prediction']+[f'{m}_prediction' for m in ALL_METHODS]:
        assert pa[col].tolist()==pb[col].tolist()
    for col in [f'{m}_novelty_score' for m in ALL_METHODS]:
        np.testing.assert_array_equal(pa[col],pb[col])


def test_predicted_class_threshold_mode_is_training_only(tmp_path, sample):
    tr, ex=sample
    result=evaluate_open_set(tr,ex,tmp_path/'class',folds=2,n_genes=12,
                             neighbors=5,threshold_mode='predicted-class')
    assert result['threshold_mode']=='predicted-class'
    for m in ALL_METHODS:
        assert len(result['thresholds_training_only'][m]['by_predicted_class'])==4
        assert result['detectors'][m]['threshold_mode']=='predicted-class'


def test_thresholds_and_rejections_not_using_external_classes():
    scores={'knn':np.array([0.2,0.5,1.0,1.5,2.0,3.0])}
    prediction=np.array(['A','A','A','B','B','B'])
    limits,support=derive_thresholds(scores,prediction,['A','B'],retention=.75,
                                     mode='predicted-class',minimum_predicted_class=2)
    assert limits['knn']['by_predicted_class']['A']<limits['knn']['by_predicted_class']['B']
    rejected, threshold=rejected_by_threshold(np.array([1.,2.]),np.array(['A','B']),
                                             limits['knn'],'predicted-class')
    assert rejected.tolist()==[True,False]


def test_invalid_inputs(tmp_path,sample):
    tr,ex=sample
    with pytest.raises(ValueError,match='neighbors'):
        evaluate_open_set(tr,ex,tmp_path/'bad',neighbors=0,n_genes=12,folds=2)
    with pytest.raises(ValueError,match='threshold_mode'):
        evaluate_open_set(tr,ex,tmp_path/'bad',threshold_mode='wrong',n_genes=12,folds=2)
