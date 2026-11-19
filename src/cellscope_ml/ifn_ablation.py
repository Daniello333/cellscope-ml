"""v0.8 controlled IFN-panel inclusion test (NOT a causal gene knockout).

Two CTRL-trained models per held-out donor share a total feature budget K:
- excluded_ifn: K non-IFN features selected within each training fold
- forced_ifn: all available predeclared IFN markers + (K - n_IFN) non-IFN features.

They are evaluated on exactly the same CTRL/STIM cells; all data-dependent
feature selection, model tuning and calibration are fitted on OTHER donors.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from .feature_selection import NonconstantKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .benchmark import _folds
from .condition_shift import IFN_MARKERS, _metrics
from .core import read_expression, scale_counts
from .robustness import _bootstrap_mean, _check_dataset, _normalize_probabilities, _sha256

ARMS = ('excluded_ifn', 'forced_ifn')


class ConstrainedGeneSelector(BaseEstimator, TransformerMixin):
    """Train-only F-test selector, with optionally forced predeclared markers.

    All indices are immutable constructor parameters to support sklearn clone.
    Gene indices and the forced set are specified before looking at labels.
    """
    def __init__(self, ifn_indices: tuple[int, ...], n_genes: int, mode: str):
        self.ifn_indices = ifn_indices
        self.n_genes = n_genes
        self.mode = mode

    def fit(self, X, y):
        if self.mode not in ARMS:
            raise ValueError(f'Unknown IFN selector mode: {self.mode}')
        total = X.shape[1]
        forbidden = set(self.ifn_indices)
        if len(forbidden) != len(self.ifn_indices) or any(i < 0 or i >= total for i in forbidden):
            raise ValueError('Invalid or duplicate IFN gene indices.')
        forced = list(self.ifn_indices) if self.mode == 'forced_ifn' else []
        allowed = np.asarray([i for i in range(total) if i not in forbidden], dtype=int)
        remaining = self.n_genes - len(forced)
        if not (remaining > 0 and remaining <= len(allowed)):
            raise ValueError('Feature budget must allow every forced IFN and at least one non-IFN gene; '
                             'also provide sufficient non-IFN genes.')
        selection = NonconstantKBest(k=remaining)
        selection.fit(X[:, allowed], y)
        self.selected_indices_ = np.array(sorted(forced + allowed[selection.get_support()].tolist()), dtype=int)
        self.n_features_in_ = total
        return self

    def transform(self, X):
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Input has a different number of genes.')
        return X[:, self.selected_indices_]

    def get_support(self):
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.selected_indices_] = True
        return mask


def evaluate_ifn_ablation(input_path: str | Path, out: str | Path, *, label='cell_type',
                          group='donor', condition='condition', input_scale='processed',
                          n_genes=50, folds=3, seed=42, threshold=0.65,
                          calibration=True, ifn_genes=IFN_MARKERS) -> dict:
    if len({label, group, condition, 'cell_id'}) != 4:
        raise ValueError('Metadata names must be distinct.')
    if folds < 2 or not 0 <= threshold <= 1:
        raise ValueError('Require folds>=2 and 0<=threshold<=1.')
    if not ifn_genes or len(set(ifn_genes)) != len(ifn_genes):
        raise ValueError('The IFN gene list must be non-empty and unique.')
    source = Path(input_path)
    md = _check_dataset(source, label, group, condition, folds)
    X, genes, ids, y, donors = read_expression(source, label=label, group=group)
    X = scale_counts(X, input_scale)
    if not (np.array_equal(ids, md.cell_id.to_numpy()) and
            np.array_equal(y, md[label].to_numpy()) and
            np.array_equal(donors, md[group].to_numpy())):
        raise ValueError('Metadata and expression rows do not align.')
    cond = md[condition].to_numpy()
    ifn_indices = tuple(i for i, g in enumerate(genes) if g in set(ifn_genes))
    n_other = len(genes) - len(ifn_indices)
    if not ifn_indices:
        raise ValueError('No IFN genes present; forced-inclusion experiment would be meaningless.')
    if n_genes <= len(ifn_indices) or n_genes > n_other:
        raise ValueError(f'Choose n_genes > {len(ifn_indices)} and <= {n_other} for matched gene budgets.')
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    predictions, probabilities, selected_rows, per_condition, cv_rows, audit_rows = [], [], [], [], [], []
    unique_donors = sorted(np.unique(donors))
    for donor in unique_donors:
        tr = np.flatnonzero((donors != donor) & (cond == 'ctrl'))
        te = np.flatnonzero(donors == donor)
        if set(donors[tr]) & set(donors[te]):
            raise AssertionError('Donor overlap detected.')
        if not len(tr) or set(y[te]) - set(y[tr]):
            raise ValueError(f'Donor {donor}: unknown cell type or empty training data.')
        group_folds = _folds(y[tr], donors[tr], folds, seed)
        for arm in ARMS:
            estimator = Pipeline([
                ('select', ConstrainedGeneSelector(ifn_indices, n_genes, arm)),
                ('scale', StandardScaler()),
                ('classify', LogisticRegression(class_weight='balanced', max_iter=1800, random_state=seed)),
            ])
            search = GridSearchCV(estimator, {'classify__C': [0.3, 3.0]},
                                  scoring='f1_macro', cv=group_folds,
                                  n_jobs=1, error_score='raise', refit=True)
            search.fit(X[tr], y[tr])
            reference = search.best_estimator_
            if calibration:
                fitted = CalibratedClassifierCV(estimator=reference, cv=group_folds,
                                                method='sigmoid', ensemble=True)
                fitted.fit(X[tr], y[tr])
            else:
                fitted = reference
            classes = np.asarray(fitted.classes_, dtype=str)
            proba = _normalize_probabilities(fitted.predict_proba(X[te]))
            pred = classes[proba.argmax(axis=1)]
            confidence = proba.max(axis=1)
            frame = pd.DataFrame({'cell_id': ids[te], 'donor': donor,
                                  'condition': cond[te], 'arm': arm, 'truth': y[te],
                                  'prediction': pred, 'confidence': confidence,
                                  'correct': pred == y[te],
                                  'status': np.where(confidence >= threshold, 'accepted', 'uncertain')})
            predictions.append(frame)
            proba_frame = pd.DataFrame(proba, columns=[f'p::{x}' for x in classes])
            proba_frame.insert(0, 'cell_id', ids[te])
            proba_frame['arm'] = arm
            probabilities.append(proba_frame)
            selector = reference.named_steps['select']
            chosen = np.asarray(genes)[selector.get_support()]
            assert len(chosen) == n_genes
            for g in chosen:
                selected_rows.append({'held_out_donor': donor, 'arm': arm, 'gene': str(g),
                                      'predeclared_ifn_marker': bool(g in set(ifn_genes)),
                                      'source': 'CV_selected_full_training_refit'})
            n_ifn_selected = sum(g in set(ifn_genes) for g in chosen)
            if n_ifn_selected != (len(ifn_indices) if arm == 'forced_ifn' else 0):
                raise AssertionError('IFN selector violated fixed experiment design.')
            cv_rows.append({'held_out_donor': donor, 'arm': arm,
                            'best_cv_macro_f1': float(search.best_score_),
                            'best_params': json.dumps(search.best_params_, sort_keys=True)})
            audit_rows.append({'held_out_donor': donor, 'arm': arm,
                               'train_donors': '|'.join(sorted(set(donors[tr]))),
                               'n_train_ctrl': len(tr), 'n_train_stim': 0,
                               'n_test_ctrl': int((cond[te] == 'ctrl').sum()),
                               'n_test_stim': int((cond[te] == 'stim').sum()),
                               'n_selected_genes': int(len(chosen)),
                               'n_selected_ifn': int(n_ifn_selected),
                               'train_test_donor_disjoint': True})
            for c in ('ctrl', 'stim'):
                condition_mask = cond[te] == c
                part = frame.loc[condition_mask]
                score = _metrics(part, proba[condition_mask], classes, threshold)
                per_condition.append({'donor': donor, 'arm': arm, 'condition': c,
                                      **score})
    prediction_table = pd.concat(predictions, ignore_index=True)
    probability_table = pd.concat(probabilities, ignore_index=True)
    if len(prediction_table) != len(ids) * 2 or prediction_table[['cell_id', 'arm']].duplicated().any():
        raise AssertionError('Unexpected prediction coverage.')
    metric_table = pd.DataFrame(per_condition)
    score = metric_table.pivot(index='donor', columns=['arm', 'condition'], values='macro_f1_fixed_classes')
    comparisons = pd.DataFrame({'donor': unique_donors,
        'stim_gain_forced_vs_excluded': [float(score.loc[d, ('forced_ifn','stim')]-score.loc[d, ('excluded_ifn','stim')]) for d in unique_donors],
        'ctrl_gain_forced_vs_excluded': [float(score.loc[d, ('forced_ifn','ctrl')]-score.loc[d, ('excluded_ifn','ctrl')]) for d in unique_donors]})
    prediction_table.to_csv(output/'ifn_ablation_predictions.csv', index=False)
    probability_table.to_csv(output/'ifn_ablation_probabilities.csv', index=False)
    metric_table.to_csv(output/'per_donor_condition_metrics.csv', index=False)
    pd.DataFrame(selected_rows).to_csv(output/'selected_genes_by_heldout_donor.csv', index=False)
    pd.DataFrame(cv_rows).to_csv(output/'inner_cv_results.csv', index=False)
    pd.DataFrame(audit_rows).to_csv(output/'fold_audit.csv', index=False)
    comparisons.to_csv(output/'paired_donor_differences.csv', index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(comparisons))
    ax.bar(x - 0.18, comparisons.stim_gain_forced_vs_excluded, width=0.36, label='STIM')
    ax.bar(x + 0.18, comparisons.ctrl_gain_forced_vs_excluded, width=0.36, label='CTRL')
    ax.axhline(0, color='gray', lw=1)
    ax.set(xticks=x, xticklabels=comparisons.donor, xlabel='Held-out donor',
           ylabel='Macro F1: forced IFN − excluded IFN',
           title='Matched feature-budget IFN panel comparison')
    ax.legend(); fig.tight_layout()
    fig.savefig(output/'ifn_ablation_per_donor.png', dpi=150)
    plt.close(fig)
    report = {'version': '0.8.0', 'analysis': 'forced_versus_excluded_IFN_feature_budget_control',
              'input_sha256': _sha256(source),
              'demo_data': bool(all(str(cid).startswith('synthetic_') for cid in ids)),
              'n_cells': int(len(ids)), 'n_donors': int(len(unique_donors)),
              'n_genes_per_model': int(n_genes), 'n_forced_ifn_genes': len(ifn_indices),
              'ifn_genes_present': [str(genes[i]) for i in ifn_indices],
              'arms': list(ARMS), 'train_condition': 'ctrl', 'calibration': bool(calibration),
              'seed': seed, 'folds': folds,
              'mean_macro_f1_by_arm_condition': {arm: {c: float(metric_table.loc[
                  (metric_table.arm == arm) & (metric_table.condition == c),
                  'macro_f1_fixed_classes'].mean()) for c in ('ctrl','stim')} for arm in ARMS},
              'paired_donor_effects': {name: _bootstrap_mean(comparisons[name].to_numpy(), seed)
                                       for name in ('stim_gain_forced_vs_excluded', 'ctrl_gain_forced_vs_excluded')},
              'limitations': [
                  'Descriptive marker-panel comparison, NOT causal gene knockout or proof of mechanism.',
                  'Equal total gene count does not imply identical non-IFN gene selection.',
                  'Only CTRL training donors; tests are from an annotated, processed, single-study dataset.',
                  'Bootstrap resamples donors, not individual cells; small donor count limits generalizability.',
                  'Calibrated models use ensemble fits; selected feature file describes a separate train-only full refit.'
              ]}
    (output/'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report
