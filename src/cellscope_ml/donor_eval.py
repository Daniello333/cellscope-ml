"""Leave-one-donor-out evaluation of cell-type prediction.

All operations with learnable parameters (feature selection, scaling,
model selection, calibration) use TRAINING donors only in each outer fold.
This is an evaluation command, not a final deployment model trainer.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut

from .benchmark import (_candidate, _folds, _probability_brier,
                        _probability_ece, AVAILABLE_MODELS)
from .core import read_expression, scale_counts


def _optional_float(value):
    return None if value is None or not np.isfinite(value) else float(value)


def _mean(values):
    kept = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(kept)) if kept else None


def donor_eval(input_path: str | Path, out: str | Path, *, label: str = 'cell_type',
               group: str = 'donor', input_scale: str = 'processed', n_genes: int = 50,
               threshold: float = 0.65, folds: int = 3, seed: int = 42,
               models: Sequence[str] = ('logistic',), calibration: bool = True) -> dict:
    """Evaluate each donor once as held-out; nested grouped model selection.

    'Unknown' denotes a true type absent from all training donors in an
    outer fold. Confidence-based rejection is NOT reliable open-set detection.
    """
    if not group or not label or group == label:
        raise ValueError('Specify separate --label and --group metadata columns.')
    if not (0 <= threshold <= 1):
        raise ValueError('--threshold must be between 0 and 1.')
    if n_genes < 1:
        raise ValueError('--n-genes must be positive.')
    if folds < 2:
        raise ValueError('--folds must be at least 2.')
    if not models or len(set(models)) != len(models) or set(models) - set(AVAILABLE_MODELS):
        raise ValueError(f'Choose unique models from {AVAILABLE_MODELS}.')

    X, genes, ids, y, groups = read_expression(input_path, label=label, group=group)
    X = scale_counts(X, input_scale)
    unique_groups = sorted(set(groups))
    if len(unique_groups) < folds + 1:
        raise ValueError(f'Need >= {folds + 1} independent donors for an outer held-out donor '
                         f'and {folds}-fold grouped CV inside training. Found {len(unique_groups)}.')
    if len(set(y)) < 2:
        raise ValueError('At least two cell types must be present.')

    # A donor is not a batch unless the original metadata supports that claim.
    sizes = pd.crosstab(pd.Series(groups, name=group), pd.Series(y, name=label))
    if (sizes.sum(axis=1) == 0).any():
        raise ValueError('Found an empty donor.')
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    sizes.to_csv(output / 'donor_celltype_counts.csv')

    prediction_frames = []
    per_donor = []
    comparisons = []
    per_cell_probas = []
    for outer_number, (train_i, test_i) in enumerate(LeaveOneGroupOut().split(X, y, groups), 1):
        held = str(groups[test_i[0]])
        assert len(set(groups[test_i])) == 1
        assert set(groups[train_i]).isdisjoint(set(groups[test_i]))
        # A cell type observed in too few TRAIN donors cannot be assessed in
        # grouped CV, so exclude it from this fold's training (not from test).
        # This decision is based only on training donors and is recorded below.
        original_train_i = train_i
        train_pairs = pd.DataFrame({'label': y[train_i], 'group': groups[train_i]}).drop_duplicates()
        donor_support = train_pairs.groupby('label')['group'].nunique()
        modelled_types = set(donor_support[donor_support >= folds].index)
        excluded_train_types = sorted(set(y[train_i]) - modelled_types)
        train_i = train_i[np.isin(y[train_i], list(modelled_types))]
        X_tr, y_tr = X[train_i], y[train_i]
        tr_groups = groups[train_i]
        train_classes = sorted(set(y_tr))
        if len(train_classes) < 2:
            raise ValueError(f'After holding out {held}, fewer than two classes '
                             f'appear in {folds} training donors. Use more donors '
                             'or reduce --folds.')
        try:
            cv = _folds(y_tr, tr_groups, folds, seed)
        except ValueError as e:
            raise ValueError(f'Cannot fairly evaluate held-out donor {held}: {e} '
                             'The training donors must contain every train class in each '
                             'inner training and validation split.') from e
        k_values = sorted(set([min(25, n_genes, X.shape[1]), min(n_genes, X.shape[1])]))
        searches = {}
        for model_name in models:
            estimator, grid = _candidate(model_name, k_values, seed)
            search = GridSearchCV(estimator, grid, cv=cv, scoring='f1_macro', n_jobs=1,
                                  refit=True, error_score='raise')
            search.fit(X_tr, y_tr)
            searches[model_name] = search
            comparisons.append({
                'held_out_donor': held, 'candidate_model': model_name,
                'cv_macro_f1_mean': float(search.best_score_),
                'cv_macro_f1_std': float(search.cv_results_['std_test_score'][search.best_index_]),
                'best_params': json.dumps(search.best_params_, sort_keys=True)
            })
        winner = sorted(models, key=lambda n: (-searches[n].best_score_, n))[0]
        best = searches[winner]
        base = best.best_estimator_
        # cv indexes refer to X_tr only; no held-out donor reaches calibration.
        if calibration:
            clf = CalibratedClassifierCV(estimator=base, cv=cv,
                                         method='sigmoid', ensemble=True)
            clf.fit(X_tr, y_tr)
        else:
            clf = base

        probas = clf.predict_proba(X[test_i]); known_classes = np.asarray(clf.classes_)
        pred = known_classes[np.argmax(probas, axis=1)]
        conf = probas.max(axis=1)
        accepted = conf >= threshold
        y_test = y[test_i]
        is_known = np.isin(y_test, known_classes)
        known_count = int(is_known.sum())
        unseen_count = int((~is_known).sum())
        if known_count:
            known_true = y_test[is_known]
            known_pred = pred[is_known]
            # Macro scores only over labels present in test or predicted;
            # class sets vary across donors, so inspect support table too.
            macro = float(f1_score(known_true, known_pred, average='macro', zero_division=0))
            bal = float(balanced_accuracy_score(known_true, known_pred))
            acc = float(accuracy_score(known_true, known_pred))
            brier = _probability_brier(known_true, probas[is_known], known_classes)
            ece = _probability_ece(known_true, probas[is_known], known_classes)
            chosen_known = accepted & is_known
            accepted_accuracy = (float(np.mean(pred[chosen_known] == y_test[chosen_known]))
                                 if chosen_known.any() else None)
        else:
            macro = bal = acc = brier = ece = accepted_accuracy = None

        per_donor.append({
            'held_out_donor': held,
            'train_donors_n': len(set(tr_groups)), 'train_cells_n': len(train_i),
            'original_train_cells_n': len(original_train_i),
            'excluded_train_cells_n': int(len(original_train_i) - len(train_i)),
            'excluded_train_types': json.dumps(excluded_train_types),
            'test_cells_n': len(test_i), 'known_test_n': known_count,
            'unseen_type_test_n': unseen_count,
            'known_accuracy': acc, 'known_macro_f1': macro,
            'known_balanced_accuracy': bal,
            'known_brier': brier, 'known_ece_10_bins': ece,
            'known_accepted_accuracy': accepted_accuracy,
            'known_accepted_n': int((accepted & is_known).sum()),
            'known_rejected_n': int((~accepted & is_known).sum()),
            'unseen_rejected_n': int((~accepted & ~is_known).sum()),
            'unseen_accepted_n': int((accepted & ~is_known).sum()),
            'selected_model': winner,
            'cv_macro_f1_train': float(best.best_score_),
            'selected_params': json.dumps(best.best_params_, sort_keys=True)
        })
        prediction_frames.append(pd.DataFrame({
            'cell_id': ids[test_i], 'held_out_donor': groups[test_i],
            'truth': y_test, 'prediction': pred, 'confidence': conf,
            'status': np.where(accepted, 'accepted', 'uncertain'),
            'true_type_known_in_training': is_known,
            'correct': pred == y_test,
        }))
        dfp = pd.DataFrame(probas, columns=[f'p::{v}' for v in known_classes])
        # Probability columns can differ by fold if unique test-only types exist.
        dfp.insert(0, 'cell_id', ids[test_i]); dfp.insert(1, 'held_out_donor', held)
        per_cell_probas.append(dfp)

    preds = pd.concat(prediction_frames, ignore_index=True)
    scores = pd.DataFrame(per_donor)
    cmp = pd.DataFrame(comparisons)
    probs = pd.concat(per_cell_probas, ignore_index=True)
    assert len(preds) == len(y) and preds.cell_id.is_unique
    assert preds.groupby('held_out_donor').size().to_dict() == pd.Series(groups).value_counts().to_dict()
    preds.to_csv(output / 'donor_predictions.csv', index=False)
    scores.to_csv(output / 'per_donor_metrics.csv', index=False)
    cmp.to_csv(output / 'per_donor_model_comparison.csv', index=False)
    probs.to_csv(output / 'donor_probabilities.csv', index=False)

    known = preds[preds.true_type_known_in_training]
    unknown = preds[~preds.true_type_known_in_training]
    accepted_known = known[known.status == 'accepted']
    summary = {
        'version': '0.5.0', 'evaluation': 'leave_one_donor_out_nested_grouped_cv',
        'data_source': str(input_path), 'label_column': label, 'donor_column': group,
        'input_scale': input_scale, 'n_donors': len(unique_groups),
        'n_cells': int(len(y)), 'n_genes': int(len(genes)),
        'n_cell_types': len(set(y)), 'n_known_evaluation_cells': int(len(known)),
        'n_unseen_type_test_cells': int(len(unknown)),
        'unseen_definition': 'True type absent from fitted classifier; rare training-only types are excluded if present in fewer inner-fold-count donors.',
        'pooled_known_accuracy': float(known.correct.mean()) if len(known) else None,
        'pooled_known_macro_f1': (float(f1_score(known.truth, known.prediction,
                                              average='macro', zero_division=0)) if len(known) else None),
        'mean_donor_known_macro_f1': _mean(scores.known_macro_f1),
        'mean_donor_known_balanced_accuracy': _mean(scores.known_balanced_accuracy),
        'mean_donor_known_accuracy': _mean(scores.known_accuracy),
        'known_coverage': float((known.status == 'accepted').mean()) if len(known) else None,
        'known_accepted_accuracy': (float(accepted_known.correct.mean()) if len(accepted_known) else None),
        'unseen_type_rejection_fraction': (float((unknown.status == 'uncertain').mean())
                                           if len(unknown) else None),
        'confidence_threshold': float(threshold),
        'models_considered': list(models), 'calibration': 'sigmoid_inner_group_cv' if calibration else 'none',
        'inner_folds': folds, 'seed': seed,
        'limitations': [
            'Synthetic demo (if used) illustrates software correctness, not biological generalization.',
            'A single real study can contain donor-specific batch effects and shared experimental confounders.',
            'Each held-out donor contributes correlated cells; cells are not independent replicates.',
            'Donor-level average is descriptive: confidence intervals require donor-aware statistical inference.',
            'A confidence cutoff cannot reliably identify previously unseen biological types.',
            'Rare cell types present in fewer donors than inner folds are excluded from each outer training set; see per_donor_metrics.csv.',
            'Model selection and calibration are donor-disjoint only if donor metadata is authentic.',
            'Preprocessing performed upstream on all cells may have leaked test donor information.',
            'Metrics for donors with rare or missing cell types are unstable and not directly comparable.',
            'No external held-out study was tested; a full validation still requires one.'
        ]
    }
    (output / 'metrics.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

    fig, ax = plt.subplots(figsize=(max(7, 0.75 * len(scores) + 3), 4.5))
    ax.bar(scores.held_out_donor, scores.known_macro_f1, label='Macro F1 (known types)')
    ax.set_ylim(0, 1.02)
    ax.set(xlabel='Held-out donor', ylabel='Known-type macro F1',
           title='Leave-one-donor-out generalization (one model refitted per donor)')
    plt.setp(ax.get_xticklabels(), rotation=35, ha='right')
    fig.tight_layout(); fig.savefig(output / 'donor_macro_f1.png', dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(7, 0.75 * len(scores) + 3), 4.5))
    accept_fraction = (scores.known_accepted_n / scores.known_test_n.replace(0, np.nan)).to_numpy()
    ax.bar(scores.held_out_donor, accept_fraction)
    ax.set_ylim(0, 1.02)
    ax.set(xlabel='Held-out donor', ylabel='Fraction of known cells accepted',
           title=f'Confidence coverage, cutoff = {threshold:g}')
    plt.setp(ax.get_xticklabels(), rotation=35, ha='right')
    fig.tight_layout(); fig.savefig(output / 'donor_coverage.png', dpi=150); plt.close(fig)
    return summary
