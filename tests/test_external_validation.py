import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import pytest

from cellscope_ml.feature_selection import NonconstantKBest
from cellscope_ml.external_validation import prepare_external_pbmc3k, validate_external
from cellscope_ml.kang import MARKERS, TYPES


def test_fold_local_removes_constant_without_losing_original_feature_indices():
    x = np.array([[0, 42, 3, 0], [1, 42, 4, 0], [5, 42, 1, 0], [6, 42, 2, 0]], dtype=float)
    y = ['B','B','T','T']
    model = NonconstantKBest(k=2).fit(x, y)
    np.testing.assert_array_equal(model.get_support(), [True, False, True, False])
    assert model.transform(x).shape == (4, 2)
    assert np.isneginf(model.scores_[1])
    with pytest.raises(ValueError, match='nonconstant'):
        NonconstantKBest(k=3).fit(x, y)


def test_pbmc3k_preparation_joins_barcode_and_uses_all_gene_denominator(tmp_path):
    genes = list(MARKERS[:60]) + ['UNSELECTED_EXTRA_GENE']
    rng = np.random.default_rng(17)
    counts = rng.poisson(3, size=(65, len(genes))).astype(float)
    counts[:, -1] = 400  # substantial library-count mass outside marker features
    cells = [f'cell_{i}' for i in range(65)]
    shuffled = cells[::-1][3:]
    raw = SimpleNamespace(X=csr_matrix(counts), var_names=genes, obs_names=cells)
    anno = SimpleNamespace(obs_names=shuffled, obs=pd.DataFrame({'louvain':[TYPES[i%4] for i in range(len(shuffled))]},index=shuffled))
    manifest = prepare_external_pbmc3k(raw, anno, tmp_path, min_genes=0)
    result = pd.read_csv(tmp_path/'pbmc3k_external.csv')
    assert manifest['cells_after_qc']==len(shuffled)
    original_id = result.iloc[0].cell_id.replace("PBMC3K_", "")
    original_idx = cells.index(original_id)
    expected = np.log1p(10000*counts[original_idx,0]/counts[original_idx].sum())
    assert result.iloc[0][genes[0]] == pytest.approx(expected, abs=1e-5)
    assert result.iloc[0].cell_type == anno.obs.loc[original_id,'louvain']


def generated_csvs(tmp_path):
    genes = list(MARKERS[:55])
    rng=np.random.default_rng(42)
    training=[]
    for donor in range(4):
        for label_idx,label in enumerate(TYPES):
            for i in range(7):
                x=rng.normal(1,0.13,len(genes));x[label_idx*4:label_idx*4+4]+=3.5
                x[-1]=0  # a completely constant gene
                training.append({'cell_id':f'K_{donor}_{label_idx}_{i}', 'donor':str(donor), 'condition':'ctrl', 'cell_type':label,
                                 **dict(zip(genes,x))})
    external=[]
    for label_idx,label in enumerate((*TYPES, 'CD8 T cells')):
        for i in range(9):
            x=rng.normal(1,0.16,len(genes));x[label_idx*4:label_idx*4+4]+=3.5
            x[-1]=0
            external.append({'cell_id':f'PB_{label_idx}_{i}', 'study':'PBMC3K_10X','cell_type':label,
                             **dict(zip(genes,x))})
    t=tmp_path/'train.csv';e=tmp_path/'external.csv'
    pd.DataFrame(training).to_csv(t,index=False);pd.DataFrame(external).to_csv(e,index=False)
    return t,e


def test_external_fit_does_not_use_external_labels(tmp_path):
    train,external = generated_csvs(tmp_path)
    a=validate_external(train,external,tmp_path/'run1',n_genes=12,folds=2)
    assert a['evaluated_n_cells'] == 36
    assert a['excluded_other_types']['CD8 T cells'] == 9
    assert a['selected_n_genes'] == 12
    selected=pd.read_csv(tmp_path/'run1'/'selected_training_genes.csv')
    assert list(MARKERS[:55])[-1] not in selected.gene.tolist()
    # Swap labels between external cells, preserving the four target classes.
    df=pd.read_csv(external)
    target=df.cell_type.isin(TYPES)
    df.loc[target,'cell_type']=np.roll(df.loc[target,'cell_type'].to_numpy(), 5)
    other=tmp_path/'relabeled.csv';df.to_csv(other,index=False)
    b=validate_external(train,other,tmp_path/'run2',n_genes=12,folds=2)
    p1=pd.read_csv(tmp_path/'run1'/'external_predictions.csv')
    p2=pd.read_csv(tmp_path/'run2'/'external_predictions.csv')
    assert p1.prediction.tolist()==p2.prediction.tolist()
    assert a['best_params']==b['best_params']
    assert len(pd.read_csv(tmp_path/'run1'/'external_probabilities.csv')) ==36


def test_external_rejects_inadequate_overlap(tmp_path):
    train,external=generated_csvs(tmp_path)
    df=pd.read_csv(external)
    cols=[c for c in df if c not in MARKERS[:40]]
    df[cols].to_csv(tmp_path/'missing.csv',index=False)
    with pytest.raises(ValueError, match='shared genes'):
        validate_external(train,tmp_path/'missing.csv',tmp_path/'run',n_genes=12,folds=2)
