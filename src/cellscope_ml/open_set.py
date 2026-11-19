"""v0.9.2: exploratory open-set benchmark with leakage-aware donor OOF thresholds.

IMPORTANT: PBMC3k has been inspected in previous versions. It is an exploratory,
NOT a fresh external validation. Both the model and rejection thresholds use
Kang cells exclusively, and external labels enter scoring only.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .benchmark import _folds
from .external_validation import read_expression_from_frame
from .feature_selection import NonconstantKBest
from .kang import TYPES
from .unknown_detection import _normalize_probabilities, _score

ALL_METHODS = ('msp', 'entropy', 'prototype_distance', 'mahalanobis', 'knn')
# Used ONLY to stratify an evaluation report, never for fitting or thresholds.
SAME_LINEAGE_UNKNOWN = {'CD8 T cells', 'FCGR3A+ Monocytes'}
OTHER_MISSING_UNKNOWN = {'Dendritic cells', 'Megakaryocytes'}


def fit_novelty_reference(model, x_train, y_train, *, neighbors=15):
    """Fit class centroids, pooled shrinkage covariance and kNN on training only."""
    z = np.asarray(model[:-1].transform(x_train), dtype=np.float64)
    classes = np.asarray(model.classes_)
    ys = np.asarray(y_train)
    centers = np.vstack([z[ys == c].mean(axis=0) for c in classes])
    labels_ix = pd.Index(classes).get_indexer(ys)
    if (labels_ix < 0).any():
        raise ValueError('Unexpected training labels.')
    residual = z - centers[labels_ix]
    cov = LedoitWolf().fit(residual)
    precision = cov.precision_
    if not np.isfinite(precision).all():
        raise ValueError('Covariance estimator returned invalid precision.')
    k = min(int(neighbors), len(z))
    if k < 1:
        raise ValueError('No training samples for kNN.')
    knn = NearestNeighbors(n_neighbors=k, algorithm='auto', metric='euclidean').fit(z)
    return {'centers': centers, 'precision': precision, 'knn': knn, 'k': k,
            'n_selected_features': int(z.shape[1]),
            'shrinkage': float(cov.shrinkage_)}


def score_novelty(model, x, ref):
    """Higher scores indicate greater dissimilarity to training cells."""
    previous = _score(model, x, ref['centers'])
    z = np.asarray(model[:-1].transform(x), dtype=np.float64)
    diff = z[:, None, :] - ref['centers'][None, :, :]
    sq = np.einsum('ncd,df,ncf->nc', diff, ref['precision'], diff, optimize=True)
    previous['mahalanobis'] = np.sqrt(np.maximum(sq.min(axis=1), 0.0) /
                                       ref['n_selected_features'])
    d, _ = ref['knn'].kneighbors(z, n_neighbors=ref['k'])
    previous['knn'] = d[:, -1] / np.sqrt(ref['n_selected_features'])
    if any(not np.isfinite(v).all() for v in previous.values()):
        raise ValueError('Non-finite novelty scores.')
    return previous


def derive_thresholds(oof, predicted_oof, classes, *, retention, mode,
                      minimum_predicted_class=20):
    """Determine thresholds from known-only donor OOF data, without external labels."""
    if mode not in ('global', 'predicted-class'):
        raise ValueError('threshold_mode must be global or predicted-class.')
    thresholds = {}
    support = {}
    for method, scores in oof.items():
        glob = float(np.quantile(scores, retention))
        thresholds[method] = {'global': glob, 'by_predicted_class': {}}
        support[method] = {}
        for c in classes:
            matched = predicted_oof == c
            n = int(matched.sum())
            support[method][str(c)] = n
            value = (float(np.quantile(scores[matched], retention))
                     if mode == 'predicted-class' and n >= minimum_predicted_class else glob)
            thresholds[method]['by_predicted_class'][str(c)] = value
    return thresholds, support


def rejected_by_threshold(scores, preds, thresholds, mode):
    if mode == 'global':
        limit = np.full(len(scores), thresholds['global'], dtype=np.float64)
    else:
        mapping = thresholds['by_predicted_class']
        limit = np.asarray([mapping[str(c)] for c in preds], dtype=np.float64)
    return np.asarray(scores > limit, dtype=bool), limit


def evaluate_open_set(train_path, external_path, out, *, n_genes=50, folds=3, seed=42,
                      train_condition='ctrl', known_retention=0.95,
                      min_feature_coverage=0.8, neighbors=15,
                      threshold_mode='global'):
    if not (0.5 < known_retention < 1):
        raise ValueError('known_retention must be in (0.5,1).')
    if threshold_mode not in ('global', 'predicted-class'):
        raise ValueError('threshold_mode must be global or predicted-class.')
    if not (1 <= neighbors <= 1000):
        raise ValueError('neighbors must be between 1 and 1000.')
    if train_condition not in ('ctrl', 'all'):
        raise ValueError('train_condition must be ctrl or all.')
    if not (0 < min_feature_coverage <= 1):
        raise ValueError('min_feature_coverage must be in (0,1].')
    if n_genes < 2:
        raise ValueError('n_genes must be >= 2.')
    tr = pd.read_csv(train_path, low_memory=False)
    ex = pd.read_csv(external_path, low_memory=False)
    for c in ('cell_id', 'cell_type', 'donor', 'condition'):
        if c not in tr.columns:
            raise ValueError(f'Missing training column {c}.')
    for c in ('cell_id', 'cell_type', 'study'):
        if c not in ex.columns:
            raise ValueError(f'Missing external column {c}.')
    if tr.cell_id.duplicated().any() or ex.cell_id.duplicated().any():
        raise ValueError('Duplicated cell IDs.')
    if set(tr.cell_id.astype(str)) & set(ex.cell_id.astype(str)):
        raise ValueError('Training and external cell IDs overlap.')
    if train_condition == 'ctrl':
        tr = tr.loc[tr.condition.astype(str).eq('ctrl')].copy()
    if tr.empty:
        raise ValueError('No training cells after filtering.')
    x_tr, genes_tr, ids_tr, y_tr, groups = read_expression_from_frame(tr, group='donor')
    x_ex, genes_ex, ids_ex, y_ex, _ = read_expression_from_frame(ex, group=None)
    if set(y_tr) != set(TYPES):
        raise ValueError('Kang training must contain exactly four known cell types.')
    common = [g for g in genes_tr if g in set(genes_ex)]
    if len(common) < n_genes or len(common)/len(genes_tr) < min_feature_coverage:
        raise ValueError('Insufficient common training and external genes.')
    x_tr = x_tr[:, pd.Index(genes_tr).get_indexer(common)]
    x_ex = x_ex[:, pd.Index(genes_ex).get_indexer(common)]
    known = np.isin(y_ex, TYPES)
    if known.all() or not known.any() or set(y_ex[known]) != set(TYPES):
        raise ValueError('External data must contain all known classes plus unknown classes.')
    splits = _folds(y_tr, groups, folds, seed)
    pipeline = Pipeline([
        ('select', NonconstantKBest(k=n_genes)),
        ('scale', StandardScaler()),
        ('classify', LogisticRegression(max_iter=1800, class_weight='balanced', random_state=seed)),
    ])
    tuned = GridSearchCV(pipeline, {'classify__C': [0.3,3.0]},
                         cv=splits, scoring='f1_macro', n_jobs=1,
                         error_score='raise').fit(x_tr, y_tr)
    final = tuned.best_estimator_
    labels = np.asarray(final.classes_)
    oof = {m: np.full(len(y_tr), np.nan) for m in ALL_METHODS}
    oof_pred = np.empty(len(y_tr), dtype=object)
    audits = []
    for i, (it, iv) in enumerate(splits, 1):
        model = clone(final).fit(x_tr[it], y_tr[it])
        if not np.array_equal(model.classes_, labels):
            raise ValueError('Classes differ across folds.')
        ref = fit_novelty_reference(model, x_tr[it], y_tr[it], neighbors=neighbors)
        scores = score_novelty(model, x_tr[iv], ref)
        for m in ALL_METHODS:
            oof[m][iv] = scores[m]
        oof_pred[iv] = model.predict(x_tr[iv])
        audits.append({'fold':i, 'train_cells':len(it), 'validation_cells':len(iv),
                       'train_donors':'|'.join(sorted(set(groups[it]))),
                       'validation_donors':'|'.join(sorted(set(groups[iv]))),
                       'donor_disjoint':set(groups[it]).isdisjoint(set(groups[iv])),
                       'mahalanobis_shrinkage':ref['shrinkage'], 'k':ref['k']})
    if any(not np.isfinite(s).all() for s in oof.values()):
        raise AssertionError('Incomplete OOF novelty scores.')
    thresholds, supports = derive_thresholds(oof, oof_pred, labels, retention=known_retention,
                                              mode=threshold_mode)
    final_ref = fit_novelty_reference(final, x_tr, y_tr, neighbors=neighbors)
    values = score_novelty(final, x_ex, final_ref)
    probability = _normalize_probabilities(final.predict_proba(x_ex))
    predicted = labels[probability.argmax(axis=1)]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audits).to_csv(out/'fold_audit.csv',index=False)
    pd.DataFrame({'cell_id':ids_tr,'donor':groups,'truth':y_tr,
                  'oof_prediction':oof_pred, **{'oof_'+m:oof[m] for m in ALL_METHODS}}).to_csv(
                      out/'training_oof_scores.csv',index=False)
    tab = pd.DataFrame({'cell_id':ids_ex,'truth_for_evaluation_only':y_ex,
                        'is_known_for_evaluation_only':known,
                        'closed_set_prediction':predicted,
                        'max_probability':probability.max(axis=1)})
    metrics, bytype, bygroup = {}, [], []
    groupings = {'known':known,
                 'unknown_related_subtype':np.isin(y_ex,list(SAME_LINEAGE_UNKNOWN)),
                 'unknown_other_missing_class':np.isin(y_ex,list(OTHER_MISSING_UNKNOWN))}
    for m in ALL_METHODS:
        rejected, limits = rejected_by_threshold(values[m],predicted,thresholds[m],threshold_mode)
        tab[m+'_novelty_score'] = values[m]
        tab[m+'_rejected'] = rejected
        tab[m+'_prediction'] = np.where(rejected, 'Unknown',predicted)
        binary = (~known).astype(int)
        known_accepted = known & ~rejected
        metrics[m] = {
            'n_all':int(len(y_ex)), 'n_known':int(known.sum()),
            'n_unknown':int((~known).sum()),
            'known_retention':float((~rejected[known]).mean()),
            'unknown_rejection_recall':float(rejected[~known].mean()),
            'unknown_false_accept_rate':float((~rejected[~known]).mean()),
            'known_reject_rate':float(rejected[known].mean()),
            'known_correct_and_accepted_fraction':float(((predicted[known]==y_ex[known]) & ~rejected[known]).mean()),
            'known_accuracy_when_accepted':(float((predicted[known_accepted] == y_ex[known_accepted]).mean())
                                           if known_accepted.any() else None),
            'unknown_precision_among_rejected':(float((~known)[rejected].mean())
                                                if rejected.any() else None),
            'unknown_auroc':float(roc_auc_score(binary,values[m])),
            'unknown_average_precision':float(average_precision_score(binary,values[m])),
            'threshold_origin':'Kang known-only grouped OOF',
            'threshold_mode':threshold_mode,
        }
        for label in sorted(set(y_ex)):
            mask = (y_ex==label)
            bytype.append({'detector':m,'source_annotation':label,
                           'is_known':bool(label in TYPES),'n':int(mask.sum()),
                           'rejected':int(rejected[mask].sum()),
                           'rejection_rate':float(rejected[mask].mean()),
                           'mean_novelty':float(values[m][mask].mean())})
        for group,mask in groupings.items():
            if mask.any():
                bygroup.append({'detector':m,'group':group,'n':int(mask.sum()),
                                'rejected':int(rejected[mask].sum()),
                                'rejection_rate':float(rejected[mask].mean())})
    tab.to_csv(out/'all_cells_predictions.csv',index=False)
    probs = pd.DataFrame(probability,columns=['p::'+str(c) for c in labels])
    probs.insert(0,'cell_id',ids_ex)
    probs.to_csv(out/'all_cells_probabilities.csv',index=False,float_format='%.17g')
    pd.DataFrame(bytype).to_csv(out/'rejection_by_cell_type.csv',index=False)
    pd.DataFrame(bygroup).to_csv(out/'rejection_by_lineage_group.csv',index=False)
    selected = np.asarray(common)[final.named_steps['select'].get_support()]
    pd.DataFrame({'gene':selected}).to_csv(out/'selected_training_genes.csv',index=False)
    plt.figure(figsize=(10,5))
    methods=list(ALL_METHODS)
    x=np.arange(len(methods)); w=0.36
    plt.bar(x-w/2,[metrics[m]['known_retention'] for m in methods],w,label='Known kept')
    plt.bar(x+w/2,[metrics[m]['unknown_rejection_recall'] for m in methods],w,label='Unknown rejected')
    plt.xticks(x,methods,rotation=25,ha='right')
    plt.ylim(0,1.05);plt.ylabel('Fraction');plt.legend();plt.tight_layout()
    plt.savefig(out/'detector_comparison.png',dpi=145)
    plt.close()
    report = {'version':'0.9.2','experiment':'exploratory known-only open-set comparison',
              'training_n_cells':int(len(y_tr)),'training_donors':int(len(set(groups))),
              'external_n_cells':int(len(y_ex)),'external_known_cells':int(known.sum()),
              'external_unknown_cells':int((~known).sum()),
              'train_condition':train_condition,'threshold_mode':threshold_mode,
              'known_retention_target_train_oof':known_retention,
              'nearest_neighbors_k':int(neighbors),'n_selected_genes':int(n_genes),
              'shared_genes':len(common),'best_params':tuned.best_params_,
              'cv_best_macro_f1':float(tuned.best_score_),
              'thresholds_training_only':thresholds,'oof_support_by_predicted_class':supports,
              'detectors':metrics,
              'interpretation_note':'Related-subtype and other-missing-class groups are evaluation-only descriptive mappings; this is NOT a trained hierarchical classifier.',
              'caveats':[
                  'PBMC3k has been inspected repeatedly since v0.9; do not select a winner using these test results.',
                  'Known 95% OOF coverage on Kang cannot guarantee coverage in PBMC3k.',
                  'Cluster-inferred PBMC3k labels are not independent biological ground truth.',
                  'Unknown cell populations include related subtypes from known lineages.',
                  'The marker panel and class ontology are fixed a priori and narrow.',
                  'Cross-study effects and source-annotation dependence remain.',
                  'Distance-based detectors can reject legitimate known cells after distribution shift.',
              ]}
    (out/'metrics.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    joblib.dump({'pipeline':final,'genes':common,'classes':list(labels),
                 'reference':final_ref,'thresholds':thresholds,'threshold_mode':threshold_mode},
                out/'open_set_model.joblib')
    return report
