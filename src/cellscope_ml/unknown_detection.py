"""Known-only novelty detection: train Kang donors, evaluate ALL PBMC3k cells.

No PBMC3k expression labels or predictions enter fitting, CV, or threshold choice.
A threshold chosen with grouped known-cell OOF scores is *not* a guarantee of
known retention in a different study. Unknown-class detection is exploratory.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .benchmark import _folds
from .external_validation import read_expression_from_frame
from .feature_selection import NonconstantKBest
from .kang import TYPES

METHODS = ('msp', 'entropy', 'prototype_distance')


def _normalize_probabilities(proba: np.ndarray) -> np.ndarray:
    values = np.asarray(proba, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Invalid probabilities.')
    den = values.sum(axis=1, keepdims=True)
    if np.any(den <= 0):
        raise ValueError('Probabilities must have positive row sums.')
    return values / den


def _prototype_fit(model: Pipeline, x: np.ndarray, y: np.ndarray):
    x_trans = model[:-1].transform(x).astype(np.float64)
    centroids = []
    for label in model.classes_:
        centroids.append(x_trans[np.asarray(y) == label].mean(axis=0))
    return np.vstack(centroids)


def _score(model: Pipeline, x: np.ndarray, centroids: np.ndarray) -> dict[str, np.ndarray]:
    p = _normalize_probabilities(model.predict_proba(x))
    entropy = -(p * np.log(np.maximum(p, 1e-300))).sum(axis=1) / np.log(p.shape[1])
    features = model[:-1].transform(x).astype(np.float64)
    # Euclidean distances to training class prototypes in SELECTED standardized
    # expression features. No external centroid or external scaling is fitted.
    dist = np.sqrt(np.mean((features[:, None, :] - centroids[None, :, :]) ** 2, axis=2)).min(axis=1)
    return {'msp': 1.0 - p.max(axis=1), 'entropy': entropy, 'prototype_distance': dist}


def _paired_scores(y_true: np.ndarray, predicted: np.ndarray,
                   novelty: np.ndarray, limit: float, known_mask: np.ndarray) -> dict:
    rejected = novelty > limit
    accepted = ~rejected
    unknown = ~known_mask
    # report all known, including refused predictions, via reject-aware accuracy
    known_good = (predicted[known_mask] == y_true[known_mask]) & accepted[known_mask]
    y_binary = unknown.astype(int)
    return {
        'n_all': int(len(y_true)), 'n_known': int(known_mask.sum()),
        'n_unknown': int(unknown.sum()),
        'known_retention': float(accepted[known_mask].mean()),
        'unknown_rejection_recall': float(rejected[unknown].mean()),
        'unknown_false_accept_rate': float(accepted[unknown].mean()),
        'known_reject_rate': float(rejected[known_mask].mean()),
        'known_correct_and_accepted_fraction': float(known_good.mean()),
        'known_accuracy_when_accepted': (float(accuracy_score(y_true[known_mask & accepted],
                         predicted[known_mask & accepted])) if np.any(known_mask & accepted) else None),
        'known_macro_f1_when_accepted': (float(f1_score(y_true[known_mask & accepted],
                         predicted[known_mask & accepted], labels=TYPES,
                         average='macro', zero_division=0)) if np.any(known_mask & accepted) else None),
        'unknown_precision_among_rejected': float(unknown[rejected].mean()) if rejected.any() else None,
        'unknown_auroc': float(roc_auc_score(y_binary, novelty)),
        'unknown_average_precision': float(average_precision_score(y_binary, novelty)),
    }


def evaluate_unknown_types(train_path: str | Path, external_path: str | Path, out: str | Path,
                           *, n_genes: int = 50, folds: int = 3, seed: int = 42,
                           train_condition: str = 'ctrl', known_retention: float = 0.95,
                           min_feature_coverage: float = 0.8) -> dict:
    """Run grouped donor out-of-fold known-only threshold selection and full test.

    Select hyperparameters by donor-grouped CV on Kang; freeze them. Fit one model
    per CV fold to obtain out-of-fold novelty scores on *known Kang cells*.
    Threshold each detector at the known_retention empirical quantile.
    Fit final model on all Kang cells. Evaluate every external PBMC3k cell only
    after thresholds are frozen. Labels from PBMC3k are exclusively used for metrics.
    """
    if train_condition not in ('ctrl', 'all'):
        raise ValueError('train_condition must be ctrl or all')
    if not 0.5 < known_retention < 1:
        raise ValueError('known_retention must be in (0.5, 1).')
    if not 0 < min_feature_coverage <= 1:
        raise ValueError('min_feature_coverage must be in (0, 1].')
    if n_genes < 2:
        raise ValueError('n_genes must be at least 2.')
    train = pd.read_csv(train_path, low_memory=False)
    external = pd.read_csv(external_path, low_memory=False)
    for col in ('cell_id', 'cell_type', 'donor', 'condition'):
        if col not in train:
            raise ValueError(f'Missing Kang training column {col}.')
    for col in ('cell_id', 'cell_type', 'study'):
        if col not in external:
            raise ValueError(f'Missing PBMC external column {col}.')
    if set(train.cell_id.astype(str)).intersection(set(external.cell_id.astype(str))):
        raise ValueError('Training and external data share cell IDs.')
    if train_condition == 'ctrl':
        train = train.loc[train.condition.astype(str).eq('ctrl')].copy()
    if train.empty:
        raise ValueError('No training rows after condition filter.')
    x_train, train_genes, train_ids, y_train, groups = read_expression_from_frame(train, group='donor')
    x_test, ext_genes, test_ids, y_test, _ = read_expression_from_frame(external, group=None)
    if set(y_train) != set(TYPES):
        raise ValueError('Kang training labels must include exactly the four known TYPES.')
    common = [g for g in train_genes if g in set(ext_genes)]
    if len(common) < n_genes or len(common) / len(train_genes) < min_feature_coverage:
        raise ValueError('Insufficient shared genes between training and external test.')
    x_train = x_train[:, pd.Index(train_genes).get_indexer(common)]
    x_test = x_test[:, pd.Index(ext_genes).get_indexer(common)]
    known_mask = np.isin(y_test, TYPES)
    if known_mask.all() or not known_mask.any():
        raise ValueError('External evaluation requires both known and unknown labeled cells.')
    if set(y_test[known_mask]) != set(TYPES):
        raise ValueError('PBMC external data must include all four known cell classes.')
    cv = _folds(y_train, groups, folds, seed)
    pipe = Pipeline([
        ('select', NonconstantKBest(k=n_genes)),
        ('scale', StandardScaler()),
        ('classify', LogisticRegression(max_iter=1800, class_weight='balanced', random_state=seed)),
    ])
    tuned = GridSearchCV(pipe, {'classify__C': [0.3, 3.0]},
                         cv=cv, scoring='f1_macro', n_jobs=1,
                         refit=True, error_score='raise')
    tuned.fit(x_train, y_train)
    final_model = tuned.best_estimator_
    classes = np.asarray(final_model.classes_)
    # CV fold models: selected features and prototype centroids trained on fold train only.
    oof = {m: np.full(len(y_train), np.nan, dtype=np.float64) for m in METHODS}
    fold_audit = []
    for fold_number, (tr, val) in enumerate(cv, start=1):
        fold_model = clone(final_model).fit(x_train[tr], y_train[tr])
        if not np.array_equal(fold_model.classes_, classes):
            raise ValueError('Class order differs across grouped folds.')
        centers = _prototype_fit(fold_model, x_train[tr], y_train[tr])
        values = _score(fold_model, x_train[val], centers)
        for m in METHODS:
            oof[m][val] = values[m]
        fold_audit.append({'fold': fold_number, 'train_cells':int(len(tr)),
                           'validation_cells':int(len(val)),
                           'train_donors':'|'.join(sorted(set(groups[tr]))),
                           'validation_donors':'|'.join(sorted(set(groups[val]))),
                           'donor_disjoint': set(groups[tr]).isdisjoint(set(groups[val]))})
    if any(np.any(~np.isfinite(s)) for s in oof.values()):
        raise AssertionError('OOF novelty scores incomplete or invalid.')
    # Scores larger => more novel. Only Kang known donor OOF scores set limits.
    limits = {m: float(np.quantile(oof[m], known_retention)) for m in METHODS}
    centers = _prototype_fit(final_model, x_train, y_train)
    scores = _score(final_model, x_test, centers)
    prob = _normalize_probabilities(final_model.predict_proba(x_test))
    predicted = classes[prob.argmax(axis=1)]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_audit).to_csv(out/'fold_audit.csv', index=False)
    pd.DataFrame({'cell_id':train_ids, 'donor':groups, 'truth':y_train,
                  **{f'oof_{m}':oof[m] for m in METHODS}}).to_csv(out/'training_oof_scores.csv',index=False)
    preds = pd.DataFrame({'cell_id':test_ids, 'truth_for_evaluation_only':y_test,
                          'is_known_for_evaluation_only':known_mask,
                          'closed_set_prediction':predicted,
                          'max_probability':prob.max(axis=1)})
    stats, bytype = {}, []
    for m in METHODS:
        rejected = scores[m] > limits[m]
        preds[f'{m}_novelty_score'] = scores[m]
        preds[f'{m}_prediction'] = np.where(rejected, 'Unknown', predicted)
        preds[f'{m}_rejected'] = rejected
        stats[m] = {**_paired_scores(y_test, predicted, scores[m], limits[m], known_mask),
                    'threshold': limits[m], 'threshold_origin':'Kang grouped known-only OOF',
                    'requested_known_retention_in_Kang':float(known_retention)}
        for label in sorted(set(y_test)):
            take = (y_test == label)
            bytype.append({'detector':m, 'source_annotation':label,
                           'is_known':bool(label in TYPES), 'n':int(take.sum()),
                           'rejection_rate':float(rejected[take].mean()),
                           'mean_novelty':float(scores[m][take].mean())})
    preds.to_csv(out/'all_cells_predictions.csv',index=False)
    pdf = pd.DataFrame(prob, columns=[f'p::{s}' for s in classes])
    pdf.insert(0,'cell_id',test_ids)
    pdf.to_csv(out/'all_cells_probabilities.csv', index=False, float_format='%.17g')
    pd.DataFrame(bytype).to_csv(out/'rejection_by_cell_type.csv',index=False)
    pd.DataFrame({'gene':np.asarray(common)[final_model.named_steps['select'].get_support()]}).to_csv(
        out/'selected_training_genes.csv',index=False)
    fig, ax = plt.subplots(figsize=(9,4.5))
    plot_types = list(sorted(set(y_test)))
    xs = np.arange(len(plot_types))
    width = 0.25
    for j,m in enumerate(METHODS):
        rates = [next(item['rejection_rate'] for item in bytype
                      if item['detector']==m and item['source_annotation']==t) for t in plot_types]
        ax.bar(xs+(j-1)*width, rates, width, label=m)
    ax.set_xticks(xs, plot_types, rotation=30, ha='right')
    ax.set_ylabel('Fraction rejected as Unknown')
    ax.set_ylim(0,1.05)
    ax.legend(fontsize=8)
    ax.set_title('Exploratory Kang→PBMC3k novelty detection (no external tuning)')
    fig.tight_layout()
    fig.savefig(out/'rejection_rates_by_type.png',dpi=150)
    plt.close(fig)
    report = {
        'version':'0.9.1', 'experiment':'known-only thresholding / external unknown detection',
        'train_n_cells':int(len(y_train)), 'train_n_donors':int(len(set(groups))),
        'train_condition':train_condition, 'external_n_cells':int(len(y_test)),
        'external_known_cells':int(known_mask.sum()),
        'external_unknown_cells':int((~known_mask).sum()),
        'external_unknown_labels': sorted(set(y_test[~known_mask])),
        'training_folds':int(folds), 'best_params':tuned.best_params_,
        'cv_best_macro_f1':float(tuned.best_score_), 'n_selected_genes':int(n_genes),
        'shared_genes':int(len(common)),
        'thresholds_from_training_only':limits, 'detectors':stats,
        'caveats':[
            'PBMC3k was inspected in earlier v0.9 experiments: this is exploratory and not a fresh preregistered external validation.',
            'External cell-type labels are expression-cluster-derived, not orthogonal biological truth.',
            'Unknown labels overlap biologically with known classes (e.g., CD8 vs CD4 T cells).',
            'Choosing the best detector after reading this evaluation would overfit PBMC3k.',
            'Kang known-only 95% OOF target does not guarantee 95% retention under cross-study shift.',
            'All external cells receive one of four class probabilities before optional rejection.',
            'Donor grouping is enforced during threshold selection, not only hyperparameter tuning.',
        ],
    }
    (out/'metrics.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    joblib.dump({'pipeline':final_model,'genes':common, 'classes':list(classes),
                 'prototypes':centers, 'limits':limits, 'training_condition':train_condition},
                out/'unknown_detector.joblib')
    return report
