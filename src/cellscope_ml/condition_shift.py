"""Evaluate robustness to IFN-beta stimulation with donor-disjoint training.

One OUTER fold per donor: fit on CTRL cells of other donors only, evaluate
CTRL and STIM cells from the same held-out donor with the SAME frozen model.
Feature selection, tuning, scaling and optional probability calibration are
restricted to training CTRL donors. Cell type annotation is provided upstream.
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
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import GridSearchCV

from .benchmark import AVAILABLE_MODELS, _candidate, _folds, _probability_brier, _probability_ece
from .core import read_expression, scale_counts

IFN_MARKERS = ('ISG15', 'IFI6', 'IFIT1', 'IFIT3', 'MX1', 'MX2', 'OAS1', 'STAT1')


def _metrics(frame: pd.DataFrame, probas: np.ndarray, classes: np.ndarray, threshold: float) -> dict:
    truth = frame['truth'].to_numpy(dtype=str)
    pred = frame['prediction'].to_numpy(dtype=str)
    confidence = frame['confidence'].to_numpy(dtype=float)
    accepted = confidence >= threshold
    known = np.isin(truth, classes)
    if not known.all():
        # The Kang benchmark is a closed-set problem; an unseen type cannot be
        # assigned a conventional recall/F1 and must not silently be scored.
        raise ValueError('A held-out donor contains a cell type absent from CTRL training donors.')
    labels = list(map(str, classes))
    return {
        'n_cells': int(len(frame)),
        'accuracy': float(accuracy_score(truth, pred)),
        # FIXED class inventory for comparable donor/condition macro F1;
        # absent true classes receive zero recall instead of being dropped.
        'macro_f1_fixed_classes': float(f1_score(truth, pred, labels=labels, average='macro', zero_division=0)),
        'macro_recall_fixed_classes': float(recall_score(truth, pred, labels=labels, average='macro', zero_division=0)),
        'brier': float(_probability_brier(truth, probas, classes)),
        'ece_10_bins': float(_probability_ece(truth, probas, classes)),
        'accepted_n': int(accepted.sum()),
        'coverage': float(accepted.mean()),
        'accepted_accuracy': float(np.mean(truth[accepted] == pred[accepted])) if accepted.any() else None,
        'accepted_errors': int(np.sum((truth != pred) & accepted)),
    }


def evaluate_condition_shift(input_path: str | Path, out: str | Path, *,
                             label: str = 'cell_type', group: str = 'donor',
                             condition: str = 'condition', input_scale: str = 'processed',
                             n_genes: int = 50, threshold: float = 0.65,
                             folds: int = 3, seed: int = 42,
                             models: Sequence[str] = ('logistic',),
                             calibration: bool = True) -> dict:
    if len({label, group, condition}) != 3:
        raise ValueError('Label, donor and condition must use distinct columns.')
    if not 0 <= threshold <= 1 or n_genes < 1 or folds < 2:
        raise ValueError('Use threshold 0..1, n_genes >=1 and folds >=2.')
    if not models or len(set(models)) != len(models) or set(models) - set(AVAILABLE_MODELS):
        raise ValueError(f'Choose unique model names from {AVAILABLE_MODELS}.')
    path = Path(input_path)
    if path.suffix.lower() != '.csv':
        raise ValueError('Use a prepared CSV with donor, cell_type and ctrl/stim condition metadata.')
    metadata = pd.read_csv(path, usecols=[group, label, condition, 'cell_id'])
    if metadata[[group, label, condition, 'cell_id']].isna().any().any():
        raise ValueError('Missing donor, cell label, condition or cell ID.')
    if metadata['cell_id'].duplicated().any():
        raise ValueError('Cell IDs must be unique.')
    conditions = metadata[condition].astype(str).to_numpy()
    if set(conditions) != {'ctrl', 'stim'}:
        raise ValueError(f'Expected both ctrl and stim only; found {sorted(set(conditions))}. '
                         'Regenerate Kang data with kang-prepare --condition all.')
    X, genes, ids, y, donors = read_expression(path, label=label, group=group)
    X = scale_counts(X, input_scale)
    if not np.array_equal(ids, metadata['cell_id'].astype(str).to_numpy()):
        raise ValueError('CSV metadata and expression cell order differ.')
    if not np.array_equal(donors, metadata[group].astype(str).to_numpy()):
        raise ValueError('CSV metadata and expression donor order differ.')
    unique_donors = sorted(np.unique(donors))
    if len(unique_donors) < folds + 1:
        raise ValueError(f'Need at least {folds + 1} independent donors.')
    donor_cond = pd.crosstab(pd.Series(donors, name='donor'), pd.Series(conditions, name='condition'))
    if (donor_cond[['ctrl', 'stim']] == 0).any().any():
        raise ValueError('Every donor must have both control and stimulated cells.')
    # No held-out donor's cells, labels or condition influence fitting.
    # Classes here are the known four-class cell-type panel, not discovered
    # using held-out donor outcomes during hyperparameter selection.
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    donor_cond.to_csv(out / 'donor_condition_counts.csv')
    all_pred, all_probs, all_metrics, all_cv, all_recall = [], [], [], [], []
    used_train_ids = set()
    for donor in unique_donors:
        train_mask = (donors != donor) & (conditions == 'ctrl')
        test_mask = donors == donor
        tr = np.flatnonzero(train_mask)
        te = np.flatnonzero(test_mask)
        assert set(donors[tr]).isdisjoint(set(donors[te]))
        assert np.all(conditions[tr] == 'ctrl')
        train_types = sorted(set(y[tr]))
        if len(train_types) < 2 or not set(y[te]).issubset(set(train_types)):
            raise ValueError(f'Donor {donor} has unseen types, or training has fewer than 2 classes.')
        # The restricted 4-cell-type Kang panel should have adequate training
        # donor support; fail loudly rather than silently eliminating classes.
        support = pd.DataFrame({'type': y[tr], 'donor': donors[tr]}).drop_duplicates().groupby('type').size()
        if (support < folds).any():
            raise ValueError(f'Donor {donor}: at least one class occurs in fewer than {folds} CTRL training donors.')
        cv = _folds(y[tr], donors[tr], folds, seed)
        k_options = sorted(set((min(n_genes, X.shape[1], 25), min(n_genes, X.shape[1]))))
        fitted = {}
        for model_name in models:
            candidate, grid = _candidate(model_name, k_options, seed)
            search = GridSearchCV(candidate, grid, scoring='f1_macro', cv=cv,
                                  refit=True, n_jobs=1, error_score='raise')
            search.fit(X[tr], y[tr]); fitted[model_name] = search
            all_cv.append({'held_out_donor': str(donor), 'model': model_name,
                           'cv_macro_f1': float(search.best_score_),
                           'best_params': json.dumps(search.best_params_, sort_keys=True)})
        winner = sorted(models, key=lambda name: (-fitted[name].best_score_, name))[0]
        search = fitted[winner]
        if calibration:
            classifier = CalibratedClassifierCV(estimator=search.best_estimator_,
                                                cv=cv, method='sigmoid', ensemble=True)
            classifier.fit(X[tr], y[tr])
        else:
            classifier = search.best_estimator_
        classes = np.asarray(classifier.classes_).astype(str)
        p = classifier.predict_proba(X[te])
        pred = classes[p.argmax(axis=1)]
        conf = p.max(axis=1)
        frame = pd.DataFrame({'cell_id': ids[te], 'donor': donors[te],
                              'condition': conditions[te], 'truth': y[te],
                              'prediction': pred, 'confidence': conf,
                              'correct': pred == y[te],
                              'status': np.where(conf >= threshold, 'accepted', 'uncertain')})
        all_pred.append(frame)
        all_probs.append(pd.DataFrame(p, columns=[f'p::{c}' for c in classes]).assign(cell_id=ids[te], donor=donor, condition=conditions[te]))
        for cond in ('ctrl', 'stim'):
            mask = frame['condition'].to_numpy() == cond
            part = frame.iloc[np.flatnonzero(mask)]
            results = _metrics(part, p[mask], classes, threshold)
            all_metrics.append({'donor': str(donor), 'condition': cond,
                                'train_control_n': int(len(tr)),
                                'selected_model': winner,
                                'cv_control_macro_f1': float(search.best_score_),
                                **results})
            for c in classes:
                sub = part[part.truth == c]
                all_recall.append({'donor': str(donor), 'condition': cond,
                                   'cell_type': str(c), 'n_test': int(len(sub)),
                                   'recall': float(sub.correct.mean()) if len(sub) else None})
    predictions = pd.concat(all_pred, ignore_index=True)
    scores = pd.DataFrame(all_metrics)
    if predictions.cell_id.duplicated().any() or len(predictions) != len(y):
        raise AssertionError('Prediction coverage must match all source cells exactly.')
    paired = scores.pivot(index='donor', columns='condition', values=['accuracy', 'macro_f1_fixed_classes', 'coverage', 'ece_10_bins'])
    paired.columns = [f'{metric}_{cond}' for metric, cond in paired.columns]
    paired = paired.reset_index()
    for metric in ('accuracy', 'macro_f1_fixed_classes', 'coverage', 'ece_10_bins'):
        paired[f'delta_{metric}_stim_minus_ctrl'] = paired[f'{metric}_stim'] - paired[f'{metric}_ctrl']
    if len(paired) != len(unique_donors):
        raise AssertionError('Some donors are missing paired control and stim metrics.')
    predictions.to_csv(out / 'condition_predictions.csv', index=False)
    pd.concat(all_probs, ignore_index=True).to_csv(out / 'condition_probabilities.csv', index=False)
    scores.to_csv(out / 'per_donor_condition_metrics.csv', index=False)
    paired.to_csv(out / 'paired_donor_differences.csv', index=False)
    pd.DataFrame(all_cv).to_csv(out / 'cv_control_only.csv', index=False)
    pd.DataFrame(all_recall).to_csv(out / 'per_celltype_recall.csv', index=False)
    deltas = paired['delta_macro_f1_fixed_classes_stim_minus_ctrl'].to_numpy(dtype=float)
    # 8 donors are the inferential unit. The interval below is descriptive
    # percentile bootstrap over DONORS (not over thousands of cells).
    rng = np.random.default_rng(seed)
    bootstrap = np.mean(rng.choice(deltas, size=(2000, len(deltas)), replace=True), axis=1)
    is_demo = all(str(x).startswith('synthetic_') for x in ids)
    summary = {
        'version': '0.6.0', 'dataset': ('SYNTHETIC technical demonstration (NOT biological evidence)'
                                          if is_demo else 'Kang-style prepared donor-condition expression data'),
        'analysis': 'train_on_control_other_donors_test_ctrl_and_stim_same_heldout_donor',
        'n_donors': len(unique_donors), 'n_cells': int(len(y)),
        'n_features': int(X.shape[1]), 'n_cell_types': int(len(np.unique(y))),
        'n_control_cells': int((conditions == 'ctrl').sum()),
        'n_stimulated_cells': int((conditions == 'stim').sum()),
        'demo_data': bool(is_demo),
        'models_compared_on_ctrl_train': list(models), 'threshold': float(threshold),
        'calibration': bool(calibration), 'inner_cv_folds': folds,
        'ctrl_donor_mean_macro_f1': float(paired.macro_f1_fixed_classes_ctrl.mean()),
        'stim_donor_mean_macro_f1': float(paired.macro_f1_fixed_classes_stim.mean()),
        'mean_paired_delta_macro_f1_stim_minus_ctrl': float(deltas.mean()),
        'descriptive_donor_bootstrap_95pct_interval_delta': [float(x) for x in np.percentile(bootstrap, [2.5, 97.5])],
        'limitations': [
            'Single study; donors are independent but lab/platform/annotations are shared.',
            'Cell types pre-annotated upstream; annotation provenance may use data from all donors.',
            'Cells are not paired one-to-one across conditions; comparison is paired by donor only.',
            'Sample composition can differ across conditions; inspect class-specific recall.',
            'Confidence is not a guarantee of correctness nor unknown-class detection.',
            'Processed Kang H5AD mirror may lack MT- features: mitochondrial QC is unassessable.',
            'Marker panel was pre-specified from immune biology, not an unbiased transcriptome benchmark.'
        ]
    }
    (out / 'metrics.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    fig, ax = plt.subplots(figsize=(9, 5))
    for _, row in paired.iterrows():
        ax.plot([0, 1], [row['macro_f1_fixed_classes_ctrl'], row['macro_f1_fixed_classes_stim']],
                marker='o', alpha=0.75, label=str(row['donor']))
    ax.set(xticks=[0, 1], xticklabels=['Control', 'IFN-beta stimulated'],
           ylim=(0, 1.03), ylabel='Macro F1 (fixed classes)',
           title='Paired-by-donor robustness to IFN-beta', xlim=(-0.15, 1.15))
    ax.legend(title='Donor', loc='lower left', bbox_to_anchor=(1.01, 0), fontsize=7)
    fig.tight_layout(); fig.savefig(out / 'condition_shift_per_donor.png', dpi=160); plt.close(fig)
    # Exploratory: marker response per donor/type, no inference about DE.
    marker_cols = [x for x in IFN_MARKERS if x in genes]
    if marker_cols:
        table = metadata[[group, label, condition]].copy()
        mapping = {str(gene): j for j, gene in enumerate(genes)}
        for gene in marker_cols:
            table[gene] = X[:, mapping[gene]]
        grouped = table.groupby([group, label, condition], observed=True)[marker_cols].mean().reset_index()
        long = grouped.melt(id_vars=[group, label, condition], var_name='gene', value_name='mean_log_normalized_expression')
        wide = long.pivot_table(index=[group, label, 'gene'], columns=condition, values='mean_log_normalized_expression')
        wide = wide.dropna(subset=['ctrl', 'stim']).reset_index()
        wide['delta_mean_log_expression_stim_minus_ctrl'] = wide['stim'] - wide['ctrl']
        wide.to_csv(out / 'exploratory_interferon_markers.csv', index=False)
        mark_plot = wide.groupby('gene')['delta_mean_log_expression_stim_minus_ctrl'].mean().sort_values()
        fig, ax = plt.subplots(figsize=(7, max(3, 0.38 * len(mark_plot) + 1)))
        ax.barh(mark_plot.index, mark_plot.to_numpy()); ax.axvline(0, color='grey', lw=1)
        ax.set(xlabel='Mean (STIM - CTRL) log-normalized expression (descriptive)',
               title='Exploratory IFN-response markers')
        fig.tight_layout(); fig.savefig(out / 'interferon_marker_shift.png', dpi=160); plt.close(fig)
    return summary


def make_synthetic_shift(path: str | Path, *, seed: int = 42, n_donors: int = 5,
                         cells_per_class_condition: int = 12) -> Path:
    """TECHNICAL test data only; not biological evidence or a model benchmark."""
    if n_donors < 4 or cells_per_class_condition < 3:
        raise ValueError('Synthetic demo requires >=4 donors and >=3 cells per class/condition.')
    rng = np.random.default_rng(seed)
    types = ('B cells', 'CD4 T cells', 'CD14+ Monocytes')
    genes = ('CD79A', 'MS4A1', 'CD3D', 'CD3E', 'LYZ', 'FCN1',
             'ISG15', 'IFI6', 'MX1', 'ACTB', 'GAPDH', 'PTPRC')
    rows = []
    for d in range(n_donors):
        donor_offset = rng.normal(0, 0.07, len(genes))
        for condition in ('ctrl', 'stim'):
            for label_number, cell_type in enumerate(types):
                for c in range(cells_per_class_condition):
                    vec = rng.normal(0.3, 0.20, len(genes)) + donor_offset
                    vec[label_number * 2: label_number * 2 + 2] += 1.0
                    if condition == 'stim':
                        vec[6:9] += 0.8  # simulated IFN-response shift
                    rows.append({'cell_id': f'synthetic_d{d}_{condition}_t{label_number}_{c}',
                                 'donor': f'SYNTH_{d}', 'condition': condition,
                                 'cell_type': cell_type,
                                 **dict(zip(genes, np.maximum(vec, 0)))})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
