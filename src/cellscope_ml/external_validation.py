"""Cross-study PBMC cell-type benchmark with fixed label ontology.

Training comes exclusively from Kang CTRL (or user-opted mixed) donors.
External PBMC3k labels are cluster-based, only for post-training scoring.
Both studies are normalized per-cell from full raw UMI totals before selecting
shared genes; downstream supervised feature selection is training-only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix
import joblib

from .benchmark import _folds, _probability_brier, _probability_ece, _coverage_table
from .core import read_expression
from .feature_selection import NonconstantKBest
from .kang import TYPES, MARKERS

SOURCE = 'Scanpy/10x PBMC3k raw counts + PBMC3k processed Louvain-derived cell-type annotations'


def prepare_external_pbmc3k(raw, annotated, out: str | Path, *, min_genes: int = 100) -> dict:
    """Join separate raw counts and annotations by barcode, never by row index."""
    names = pd.Index(map(str, raw.var_names))
    obs_raw = pd.Index(map(str, raw.obs_names))
    obs_anno = pd.Index(map(str, annotated.obs_names))
    if not obs_raw.is_unique or not obs_anno.is_unique:
        raise ValueError('Non-unique barcodes in PBMC3k source.')
    if 'louvain' not in annotated.obs:
        raise ValueError('Missing manually annotated Louvain cell types in processed PBMC3k.')
    common = obs_raw.intersection(obs_anno, sort=False)
    if len(common) < 50:
        raise ValueError(f'Only {len(common)} matching cell barcodes between raw and annotated PBMC3k.')
    if sparse.issparse(raw.X):
        matrix = raw.X.tocsr()
        row_index = obs_raw.get_indexer(common)
        chunk = matrix[row_index]
        totals = np.asarray(chunk.sum(axis=1)).ravel()
        detected = np.asarray(chunk.getnnz(axis=1)).ravel()
    else:
        arr = np.asarray(raw.X)
        chunk = arr[obs_raw.get_indexer(common)]
        totals = np.asarray(chunk.sum(axis=1)).ravel()
        detected = np.count_nonzero(chunk, axis=1)
    # Select only predeclared marker gene symbols and resolve duplicates to first hit.
    lookup = {}
    duplicates = []
    for i, name in enumerate(names):
        if name in lookup:
            duplicates.append(name)
        else:
            lookup[name] = i
    genes = [g for g in MARKERS if g in lookup]
    if len(genes) < 50:
        raise ValueError('Insufficient shared immune marker symbols in external raw counts.')
    mask = np.asarray((totals > 0) & (detected >= min_genes), dtype=bool)
    if not mask.any():
        raise ValueError('No PBMC3k cells passed basic full-transcriptome QC.')
    kept = common[mask]
    gene_ix = [lookup[g] for g in genes]
    if sparse.issparse(chunk):
        values = chunk[mask][:, gene_ix].toarray().astype(np.float64)
    else:
        values = chunk[mask][:, gene_ix].astype(np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('External raw count matrix contains invalid values.')
    norm = np.log1p(10000.0 * values / totals[mask, None]).astype(np.float32)
    labels = annotated.obs.loc[kept, 'louvain'].astype(str).to_numpy()
    df = pd.DataFrame(norm, columns=genes)
    df.insert(0, 'cell_type', labels)
    df.insert(0, 'cell_id', ['PBMC3K_' + x for x in kept])
    df.insert(1, 'study', 'PBMC3k_10x')
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    df.to_csv(output / 'pbmc3k_external.csv', index=False, float_format='%.9g')
    manifest = {
        'source': SOURCE, 'label_source': 'processed PBMC3k louvain clusters (not independent ground truth)',
        'raw_n_cells': int(len(obs_raw)), 'barcodes_intersection': int(len(common)),
        'cells_after_qc': int(len(kept)), 'n_marker_genes': len(genes),
        'excluded_non_target_labels': sorted(set(labels) - set(TYPES)),
        'target_labels': list(TYPES), 'duplicate_raw_gene_symbols_first_used': sorted(set(duplicates)),
        'normalization': 'log1p(raw_count_of_gene / all_gene_UMI_total * 10000)',
        'training_role': 'EXTERNAL_TEST_ONLY; do not use for feature ranking, model tuning, calibration',
        'note': 'PBMC3k is one external dataset; four-cell-type closed-set evaluation, nonmatching types excluded from scoring.',
    }
    (output / 'external_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


def prepare_downloaded_pbmc3k(out: str | Path, raw_h5ad: str | None = None,
                              labels_h5ad: str | None = None, min_genes: int = 100) -> dict:
    try:
        import scanpy as sc
    except ImportError as exc:
        raise ImportError('Install: python -m pip install -e ".[external]"') from exc
    if (raw_h5ad is None) != (labels_h5ad is None):
        raise ValueError('Provide both --raw-h5ad and --labels-h5ad, or neither to download via Scanpy.')
    raw = sc.read_h5ad(raw_h5ad) if raw_h5ad else sc.datasets.pbmc3k()
    annotated = sc.read_h5ad(labels_h5ad) if labels_h5ad else sc.datasets.pbmc3k_processed()
    return prepare_external_pbmc3k(raw, annotated, out, min_genes=min_genes)


def validate_external(train_path: str | Path, external_path: str | Path, out: str | Path,
                      *, n_genes: int = 50, folds: int = 3, seed: int = 42,
                      train_condition: str = 'ctrl', threshold: float = 0.65,
                      min_feature_coverage: float = 0.8) -> dict:
    if train_condition not in {'ctrl', 'all'}:
        raise ValueError('train_condition must be ctrl or all')
    if not (0 <= threshold <= 1):
        raise ValueError('threshold must be between 0 and 1')
    if not (0 < min_feature_coverage <= 1):
        raise ValueError('min_feature_coverage must be in (0,1]')
    train = pd.read_csv(train_path, low_memory=False)
    ext = pd.read_csv(external_path, low_memory=False)
    for key in ('cell_type','donor','condition','cell_id'):
        if key not in train:
            raise ValueError(f'Training file lacks {key!r}. Use Kang prepared CSV with real donor metadata.')
    for key in ('cell_type','cell_id','study'):
        if key not in ext:
            raise ValueError(f'External file lacks {key!r}. Use external-pbmc3k-prepare.')
    if (set(train.cell_id.astype(str)) & set(ext.cell_id.astype(str))):
        raise ValueError('The training and external test files share cell IDs.')
    if train_condition == 'ctrl':
        train = train.loc[train.condition.astype(str).eq('ctrl')].copy()
    if not len(train):
        raise ValueError('Empty Kang training set.')
    train_x, train_genes, train_ids, y_train, groups = read_expression_from_frame(train, group='donor')
    test_x, test_genes, test_ids, y_test, _ = read_expression_from_frame(ext, group=None)
    if set(y_train) != set(TYPES):
        raise ValueError(f'Training labels {sorted(set(y_train))} do not match fixed four-type ontology {TYPES}.')
    common = [g for g in train_genes if g in set(test_genes)]
    feature_coverage = len(common) / len(train_genes)
    if len(common) < n_genes or feature_coverage < min_feature_coverage:
        raise ValueError(f'Only {len(common)}/{len(train_genes)} shared genes ({feature_coverage:.1%}); '
                         f'requires {n_genes} genes and at least {min_feature_coverage:.0%} marker coverage. '
                         'Do not fill missing genes with zeros; use compatible expression matrices.')
    # Restrict to overlapping genes before CV, using feature *names*, never external cell-type labels.
    ix_train = pd.Index(train_genes).get_indexer(common)
    ix_test = pd.Index(test_genes).get_indexer(common)
    Xtr = train_x[:, ix_train]
    Xt = test_x[:, ix_test]
    mask = np.isin(y_test, TYPES)
    excluded = pd.Series(y_test[~mask]).value_counts().to_dict()
    if not mask.any():
        raise ValueError('No matching four cell types in external dataset.')
    if set(y_test[mask]) != set(TYPES):
        raise ValueError(f'External dataset lacks target types: {set(TYPES) - set(y_test[mask])}')
    if len(set(groups)) < folds:
        raise ValueError('Not enough Kang donors for donor-disjoint training CV.')
    cv = _folds(y_train, groups, folds, seed)
    pipe = Pipeline([
        ('select', NonconstantKBest(k=n_genes)),
        ('scale', StandardScaler()),
        ('classify', LogisticRegression(max_iter=1800, class_weight='balanced', random_state=seed)),
    ])
    search = GridSearchCV(pipe, {'classify__C': [0.3, 3.0]}, cv=cv,
                          scoring='f1_macro', n_jobs=1, refit=True, error_score='raise')
    search.fit(Xtr, y_train)
    model = search.best_estimator_
    # External dataset is used only once, AFTER tuning and final refit.
    proba = model.predict_proba(Xt[mask]).astype(np.float64)
    proba /= proba.sum(axis=1, keepdims=True)
    classes = model.classes_.astype(str)
    truth = y_test[mask]
    pred = classes[proba.argmax(axis=1)]
    cm = confusion_matrix(truth, pred, labels=TYPES)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    selected = np.array(common)[model.named_steps['select'].get_support()]
    pd.DataFrame({'gene':selected}).to_csv(out/'selected_training_genes.csv', index=False)
    pred_df = pd.DataFrame({'cell_id':test_ids[mask], 'truth':truth, 'prediction':pred,
                           'confidence':proba.max(axis=1), 'correct':pred==truth,
                           'status':np.where(proba.max(axis=1)>=threshold,'accepted','uncertain')})
    pred_df.to_csv(out/'external_predictions.csv', index=False)
    prob_df = pd.DataFrame(proba, columns=['p::'+str(c) for c in classes])
    prob_df.insert(0,'cell_id',test_ids[mask]); prob_df.to_csv(out/'external_probabilities.csv', index=False)
    pd.DataFrame(cm,index=TYPES,columns=TYPES).to_csv(out/'confusion_matrix.csv')
    pd.DataFrame(classification_report(truth,pred,labels=TYPES,output_dict=True,zero_division=0)).T.to_csv(out/'class_report.csv')
    _coverage_table(truth,proba,classes,[0.0,0.5,0.65,0.75,0.85,0.95]).to_csv(out/'threshold_coverage.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,5)); ax.imshow(cm,cmap='Blues')
    ax.set(xticks=np.arange(4),yticks=np.arange(4), xticklabels=TYPES,yticklabels=TYPES,
           xlabel='Predicted',ylabel='Reference annotation',title='External PBMC3k (four known types)')
    plt.setp(ax.get_xticklabels(),rotation=25,ha='right',rotation_mode='anchor')
    for i in range(4):
        for j in range(4): ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=9)
    fig.tight_layout();fig.savefig(out/'external_confusion_matrix.png',dpi=140);plt.close(fig)
    report = {
        'dataset_train': 'Kang 2018', 'dataset_external': '10x PBMC3k / Scanpy',
        'split': 'train exclusively Kang donors; PBMC3k never used in fitting or tuning',
        'train_condition': train_condition,'train_n_cells':int(len(y_train)),
        'train_n_donors':int(len(set(groups))), 'external_n_cells':int(len(y_test)),
        'evaluated_n_cells':int(mask.sum()), 'excluded_other_types':{str(k):int(v) for k,v in excluded.items()},
        'accuracy':float(accuracy_score(truth,pred)),
        'macro_f1':float(f1_score(truth,pred,labels=TYPES,average='macro',zero_division=0)),
        'balanced_accuracy':float(balanced_accuracy_score(truth,pred)),
        'multiclass_brier':_probability_brier(truth,proba,classes),
        'ece_10_bins':_probability_ece(truth,proba,classes),
        'selected_n_genes':int(len(selected)), 'train_n_genes':int(len(train_genes)),
        'external_n_genes':int(len(test_genes)), 'overlapping_n_genes':len(common),
        'overlap_fraction_train':float(feature_coverage),
        'cv_best_f1_macro':float(search.best_score_), 'best_params':search.best_params_,
        'confidence_note':'Uncalibrated logistic probabilities; ECE/Brier descriptive only.',
        'caveats':[
            'PBMC3k cell-type labels originate from manual interpretations of expression-based Louvain clusters, not orthogonal ground truth.',
            'Only the four matching cell types are scored (closed set); cells from other classes are excluded.',
            'Gene panel chosen a priori for immunity; large cross-study technology/processing and annotation effects remain.',
            'Kang processed annotations may be influenced by the full original study; no independence of source annotation pipeline claimed.',
        ],
    }
    (out/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    joblib.dump({'pipeline':model, 'genes':common, 'classes':list(classes), 'train_condition':train_condition},out/'model.joblib')
    return report


def read_expression_from_frame(frame: pd.DataFrame, *, group: str | None):
    # Match core.read_expression reserved metadata policy without reloading files.
    reserved={'cell_id','cell_type','donor','condition','study','batch','stim','replicate',
              'patient_id','sample_id','n_counts','n_genes','pct_mito','total_counts',
              'n_genes_by_counts','detected_genes','mito_pct','pass_qc'}
    columns=[c for c in frame if c not in reserved and pd.api.types.is_numeric_dtype(frame[c])]
    if not columns or pd.Index(columns).has_duplicates:
        raise ValueError('No valid unique gene columns.')
    if frame[columns].isna().any().any():
        raise ValueError('Expression matrix contains missing values.')
    mat=frame[columns].to_numpy(dtype=np.float32)
    if not np.isfinite(mat).all():
        raise ValueError('Expression matrix contains nonfinite values.')
    if len(set(frame.cell_id.astype(str))) != len(frame):
        raise ValueError('Duplicate cell IDs.')
    return mat, np.asarray(columns), frame.cell_id.astype(str).to_numpy(), frame.cell_type.astype(str).to_numpy(), (frame[group].astype(str).to_numpy() if group else None)
