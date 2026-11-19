"""v0.8: predeclared strategies to test robustness to IFN-beta.

Three training strategies, SAME outer held-out donors and cells:
 A (ctrl_full): CTRL-only training, complete a priori immune-gene panel.
 B (ctrl_no_ifn): CTRL-only training, fixed 8-gene IFN marker ablation.
 C (mixed_full): CTRL+STIM training in OTHER donors, complete panel;
    donor-by-cell-type training counts are MATCHED to A/B.

For each strategy, grouped inner CV and optional probability calibration only
access TRAINING donors. No use of test-donor labels for model choice, scaling,
feature selection or calibration. External normalization provenance remains an
upstream limitation. The output is an observational benchmark, not causality.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV

from .benchmark import AVAILABLE_MODELS, _candidate, _folds
from .condition_shift import IFN_MARKERS, _metrics, make_synthetic_shift
from .core import read_expression, scale_counts

STRATEGIES = {
    "ctrl_full": {"train_conditions": ["ctrl"], "remove_ifn": False},
    "ctrl_no_ifn": {"train_conditions": ["ctrl"], "remove_ifn": True},
    "mixed_full": {"train_conditions": ["ctrl", "stim"], "remove_ifn": False},
}


def _normalize_probabilities(proba: np.ndarray) -> np.ndarray:
    """Normalize predict_proba output in float64 before CSV export.

    Some estimators produce float32 probabilities whose row sums deviate
    from one at ~1e-7; downstream tools should not depend on that noise.
    """
    p = np.asarray(proba, dtype=np.float64)
    if p.ndim != 2 or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError('Predicted class probabilities must be a finite, non-negative 2D array.')
    row_sums = p.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError('Predicted probabilities contain an empty row.')
    return p / row_sums


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _bootstrap_mean(values: np.ndarray, seed: int, iterations: int = 4000) -> dict:
    """Nonparametric donor bootstrap, descriptive only, no iid-cell assumption."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return {"mean": None, "ci95_percentile": None, "n_donors": 0}
    rng = np.random.default_rng(seed)
    samples = rng.choice(arr, size=(iterations, len(arr)), replace=True).mean(axis=1)
    return {"mean": float(arr.mean()), "ci95_percentile": [float(x) for x in np.percentile(samples, [2.5, 97.5])],
            "n_donors": int(len(arr))}


def _check_dataset(path: Path, label: str, group: str, condition: str, folds: int):
    if path.suffix.lower() != '.csv':
        raise ValueError('Robustness comparison expects prepared CSV with cell_id, donor, condition, cell_type.')
    metadata = pd.read_csv(path, usecols=['cell_id', label, group, condition])
    if metadata.isna().any().any() or metadata['cell_id'].duplicated().any():
        raise ValueError('Cell IDs must be unique and all metadata columns must be present and non-null.')
    metadata = metadata.astype(str)
    cond = metadata[condition].to_numpy()
    if set(cond) != {'ctrl', 'stim'}:
        raise ValueError('Both ctrl and stim conditions must be present; rerun kang-prepare --condition all.')
    donors = metadata[group].to_numpy()
    by_donor = pd.crosstab(pd.Series(donors), pd.Series(cond))
    if (by_donor.loc[:, ['ctrl', 'stim']] == 0).any().any():
        raise ValueError('Every donor needs CTRL and STIM samples for paired comparison.')
    if len(by_donor) < folds + 1:
        raise ValueError(f'At least {folds+1} donors needed for {folds}-fold inner grouped CV.')
    return metadata



def _matched_mixed_train_indices(donors: np.ndarray, y: np.ndarray, cond: np.ndarray,
                                 heldout: str, seed: int) -> np.ndarray:
    """Select mixed CTRL+STIM with exactly the CTRL-only donor/class sample counts.

    Uses only OTHER donors. No test-donor labels, expression or conditions
    affect training-set composition. If STIM cells are scarce in a stratum,
    fall back to CTRL to preserve the stratum's original sample size.
    """
    ctrl_idx = np.flatnonzero((donors != heldout) & (cond == 'ctrl'))
    rng = np.random.default_rng(seed)
    chosen = []
    for d in sorted(set(donors[ctrl_idx])):
        in_d = ctrl_idx[donors[ctrl_idx] == d]
        for cls in sorted(set(y[in_d])):
            ctrl = in_d[y[in_d] == cls]
            stim = np.flatnonzero((donors == d) & (cond == 'stim') & (y == cls))
            n = len(ctrl)
            n_stim = min((n + 1) // 2, len(stim))
            n_ctrl = n - n_stim
            chosen.extend(rng.choice(ctrl, size=n_ctrl, replace=False).tolist())
            if n_stim:
                chosen.extend(rng.choice(stim, size=n_stim, replace=False).tolist())
    indices = np.sort(np.asarray(chosen, dtype=int))
    if len(indices) != len(ctrl_idx):
        raise AssertionError('Mixed training sample budget differs from CTRL training sample budget.')
    return indices

def _train_one(X: np.ndarray, y: np.ndarray, donors: np.ndarray, train_idx: np.ndarray,
               n_genes: int, folds: int, seed: int, models: Sequence[str],
               calibration: bool):
    group_cv = _folds(y[train_idx], donors[train_idx], folds, seed)
    kmax = min(n_genes, X.shape[1])
    k_choices = sorted({min(25, kmax), kmax})
    searches = {}
    for name in models:
        candidate, grid = _candidate(name, k_choices, seed)
        search = GridSearchCV(candidate, grid, scoring='f1_macro', cv=group_cv,
                              refit=True, n_jobs=1, error_score='raise')
        search.fit(X[train_idx], y[train_idx])
        searches[name] = search
    # Explicit deterministic tie break independent of dictionary insertion order.
    winner = sorted(searches, key=lambda name: (-searches[name].best_score_, name))[0]
    best = searches[winner]
    if calibration:
        # CV indexes are relative to training sample order. The cloned pipeline
        # refits supervised selection only on the relevant inner training fold.
        model = CalibratedClassifierCV(estimator=best.best_estimator_, cv=group_cv,
                                       method='sigmoid', ensemble=True)
        model.fit(X[train_idx], y[train_idx])
    else:
        model = best.best_estimator_
    return model, winner, best, searches


def compare_strategies(input_path: str | Path, out: str | Path, *,
                       label: str = 'cell_type', group: str = 'donor',
                       condition: str = 'condition', input_scale: str = 'processed',
                       n_genes: int = 50, threshold: float = 0.65,
                       folds: int = 3, seed: int = 42,
                       models: Sequence[str] = ('logistic',),
                       calibration: bool = True,
                       ifn_genes: Sequence[str] = IFN_MARKERS) -> dict:
    if len({label, group, condition, 'cell_id'}) != 4:
        raise ValueError('Metadata field names must be distinct.')
    if not 0 <= threshold <= 1 or n_genes < 1 or folds < 2:
        raise ValueError('Require 0<=threshold<=1, n_genes>=1 and folds>=2.')
    if not models or len(set(models)) != len(models) or set(models) - set(AVAILABLE_MODELS):
        raise ValueError(f'Choose unique algorithms from {AVAILABLE_MODELS}.')
    if not ifn_genes or len(set(ifn_genes)) != len(ifn_genes):
        raise ValueError('Predeclared IFN marker list must be non-empty and unique.')
    source = Path(input_path)
    md = _check_dataset(source, label, group, condition, folds)
    X, genes, ids, y, donors = read_expression(source, label=label, group=group)
    X = scale_counts(X, input_scale)
    if not (np.array_equal(ids, md.cell_id.to_numpy()) and
            np.array_equal(y, md[label].to_numpy()) and
            np.array_equal(donors, md[group].to_numpy())):
        raise ValueError('Expression and metadata row order do not agree.')
    cond = md[condition].to_numpy()
    unique_donors = sorted(np.unique(donors))
    all_genes = set(map(str, genes))
    excluded = sorted(all_genes & set(ifn_genes))
    if not excluded:
        raise ValueError('No predeclared IFN genes were found; ablation would be a no-op.')
    if len(excluded) == len(genes):
        raise ValueError('IFN ablation would remove all available genes.')
    feature_masks = {
        'ctrl_full': np.ones(len(genes), dtype=bool),
        'ctrl_no_ifn': np.asarray([g not in set(ifn_genes) for g in genes]),
        'mixed_full': np.ones(len(genes), dtype=bool),
    }
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    pred_rows, prob_rows, metric_rows, recall_rows, cv_rows, audit_rows = [], [], [], [], [], []
    selected_rows, importance_rows = [], []
    for donor in unique_donors:
        te = np.flatnonzero(donors == donor)
        test_ids = ids[te]
        true = y[te]
        baseline_class_inventory = None
        for strategy, plan in STRATEGIES.items():
            train_cond_mask = np.isin(cond, plan['train_conditions'])
            tr = np.flatnonzero((donors != donor) & train_cond_mask)
            if strategy == 'mixed_full':
                tr = _matched_mixed_train_indices(donors, y, cond, donor, seed)
            if not len(tr) or set(donors[tr]) & set(donors[te]):
                raise AssertionError('Outer donor leakage or empty training set.')
            if strategy != 'mixed_full' and not np.all(cond[tr] == 'ctrl'):
                raise AssertionError('CTRL-only strategy accidentally trained on STIM.')
            classes_seen = set(y[tr])
            if len(classes_seen) < 2 or not set(true).issubset(classes_seen):
                raise ValueError(f'Donor {donor}: a test cell type is unknown to training donors.')
            if baseline_class_inventory is None:
                baseline_class_inventory = classes_seen
            elif classes_seen != baseline_class_inventory:
                raise ValueError('Training strategies have different class inventories.')
            df_support = (pd.DataFrame({'cell_type': y[tr], 'donor': donors[tr]})
                          .drop_duplicates().groupby('cell_type').size())
            if (df_support < folds).any():
                raise ValueError(f'Donor {donor}: class with fewer than {folds} training donors.')
            feature_mask = feature_masks[strategy]
            X_sub = X[:, feature_mask]
            clf, winner, best, searches = _train_one(X_sub, y, donors, tr,
                                                     n_genes, folds, seed, models, calibration)
            # Auditable training-only refit from GridSearchCV: with calibration,
            # these coefficients describe the separate uncalibrated refit, NOT
            # the distinct calibration-ensemble estimators used for prediction.
            pipeline = best.best_estimator_
            select = pipeline.named_steps['select']
            names = np.asarray(genes)[feature_mask]
            chosen_names = names[select.get_support()]
            scores = select.scores_
            if len(chosen_names) != int(select.get_support().sum()):
                raise AssertionError('Selected feature map is inconsistent.')
            for gene_index in np.flatnonzero(select.get_support()):
                selected_rows.append({'held_out_donor': donor, 'strategy': strategy,
                                      'selected_model': winner, 'gene': str(names[gene_index]),
                                      'f_score_training_only': (float(scores[gene_index])
                                          if np.isfinite(scores[gene_index]) else None),
                                      'predeclared_ifn_marker': bool(names[gene_index] in ifn_genes),
                                      'model_source': 'cv_selected_full_training_refit'})
            model = pipeline.named_steps['classify']
            if winner == 'logistic':
                coef = np.asarray(model.coef_)
                class_labels = list(map(str, model.classes_))
                if coef.shape[0] == 1 and len(class_labels) == 2:
                    class_labels = [class_labels[1]]  # Positive class log-odds only
                for j, cls in enumerate(class_labels):
                    for feature, weight in zip(chosen_names, coef[j]):
                        importance_rows.append({'held_out_donor': donor, 'strategy': strategy,
                                                'cell_type': cls, 'gene': str(feature),
                                                'standardized_logit_coefficient': float(weight),
                                                'coefficient_source': 'full_training_refit_not_calibrated_ensemble'})
            classes = np.asarray(clf.classes_, dtype=str)
            p = _normalize_probabilities(clf.predict_proba(X_sub[te]))
            predicted = classes[p.argmax(axis=1)]
            confidence = p.max(axis=1)
            accepted = confidence >= threshold
            frame = pd.DataFrame({
                'cell_id': test_ids, 'donor': donor, 'condition': cond[te],
                'strategy': strategy, 'truth': true, 'prediction': predicted,
                'confidence': confidence, 'correct': predicted == true,
                'status': np.where(accepted, 'accepted', 'uncertain'),
            })
            pred_rows.append(frame)
            probs = pd.DataFrame(p, columns=[f'p::{c}' for c in classes])
            probs.insert(0, 'cell_id', test_ids)
            probs['strategy'] = strategy
            prob_rows.append(probs)
            for model_name, search in searches.items():
                cv_rows.append({'held_out_donor': donor, 'strategy': strategy, 'model': model_name,
                                'cv_macro_f1': float(search.best_score_),
                                'best_params': json.dumps(search.best_params_, sort_keys=True)})
            audit_rows.append({
                'held_out_donor': donor, 'strategy': strategy,
                'train_donors': '|'.join(sorted(set(donors[tr]))),
                'train_conditions': '|'.join(sorted(set(cond[tr]))),
                'n_train': int(len(tr)), 'n_test': int(len(te)),
                'n_train_ctrl': int(np.sum(cond[tr] == 'ctrl')),
                'n_train_stim': int(np.sum(cond[tr] == 'stim')),
                'n_features_available': int(feature_mask.sum()),
                'n_ifn_features_removed': int(len(excluded) if strategy == 'ctrl_no_ifn' else 0),
                'n_test_ctrl': int((cond[te] == 'ctrl').sum()),
                'n_test_stim': int((cond[te] == 'stim').sum()),
                'selected_model': winner, 'best_params': json.dumps(best.best_params_, sort_keys=True),
                'no_train_test_donor_overlap': bool(not (set(donors[tr]) & set(donors[te]))),
            })
            for c in ('ctrl', 'stim'):
                mask = cond[te] == c
                part = frame.loc[mask].copy()
                met = _metrics(part, p[mask], classes, threshold)
                metric_rows.append({'donor': donor, 'strategy': strategy, 'condition': c,
                                    'selected_model': winner, 'train_n': int(len(tr)), **met})
                for cell_type in classes:
                    cell_subset = part.loc[part['truth'] == cell_type]
                    recall_rows.append({'donor': donor, 'strategy': strategy, 'condition': c,
                                        'cell_type': cell_type, 'n_test': len(cell_subset),
                                        'recall': (float(cell_subset.correct.mean()) if len(cell_subset) else None)})
    pred = pd.concat(pred_rows, ignore_index=True)
    prob = pd.concat(prob_rows, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)
    cv_table = pd.DataFrame(cv_rows)
    audit = pd.DataFrame(audit_rows)
    per_type = pd.DataFrame(recall_rows)
    expected = {(str(c), s) for c in ids for s in STRATEGIES}
    observed = {(str(cid), s) for cid, s in pred[['cell_id', 'strategy']].itertuples(index=False, name=None)}
    if len(pred) != len(ids) * 3 or expected != observed or pred[['cell_id','strategy']].duplicated().any():
        raise AssertionError('Every input cell must receive exactly one prediction per strategy.')
    if not audit.no_train_test_donor_overlap.all():
        raise AssertionError('Fold donor overlap detected.')
    # Columns are per-donor condition-specific scores; direct pairing by donor
    # and condition avoids pseudoreplication and differing class composition.
    wide = metrics.pivot(index='donor', columns=['strategy','condition'], values='macro_f1_fixed_classes')
    rows = []
    for donor in unique_donors:
        row = {'donor': donor}
        for strategy in STRATEGIES:
            row[f'{strategy}_ctrl_f1'] = float(wide.loc[donor, (strategy,'ctrl')])
            row[f'{strategy}_stim_f1'] = float(wide.loc[donor, (strategy,'stim')])
            row[f'{strategy}_shift_stim_minus_ctrl'] = row[f'{strategy}_stim_f1'] - row[f'{strategy}_ctrl_f1']
            row[f'{strategy}_stim_gain_vs_ctrl_full'] = row[f'{strategy}_stim_f1'] - float(wide.loc[donor, ('ctrl_full','stim')])
            row[f'{strategy}_ctrl_gain_vs_ctrl_full'] = row[f'{strategy}_ctrl_f1'] - float(wide.loc[donor, ('ctrl_full','ctrl')])
        rows.append(row)
    paired = pd.DataFrame(rows)
    pred.to_csv(output / 'strategy_predictions.csv', index=False)
    prob.to_csv(output / 'strategy_probabilities.csv', index=False)
    metrics.to_csv(output / 'per_donor_strategy_condition_metrics.csv', index=False)
    per_type.to_csv(output / 'per_celltype_recall.csv', index=False)
    paired.to_csv(output / 'paired_strategy_differences.csv', index=False)
    cv_table.to_csv(output / 'inner_cv_results.csv', index=False)
    audit.to_csv(output / 'fold_audit.csv', index=False)
    chosen_table = pd.DataFrame(selected_rows)
    chosen_table.to_csv(output / 'selected_genes_by_heldout_donor.csv', index=False)
    pd.DataFrame(importance_rows, columns=[
        'held_out_donor', 'strategy', 'cell_type', 'gene',
        'standardized_logit_coefficient', 'coefficient_source'
    ]).to_csv(output / 'logistic_coefficients_by_heldout_donor.csv', index=False)
    stability = (chosen_table.groupby(['strategy', 'gene'], as_index=False)
                 .agg(n_heldout_donors_selected=('held_out_donor', 'nunique'),
                      is_ifn_marker=('predeclared_ifn_marker', 'first')))
    stability['selection_frequency'] = stability.n_heldout_donors_selected / len(unique_donors)
    stability.sort_values(['strategy', 'n_heldout_donors_selected', 'gene'],
                          ascending=[True, False, True]).to_csv(output / 'gene_selection_stability.csv', index=False)
    # Frequency is across overlapping outer training refits, not independent evidence.
    top = (stability.sort_values(['n_heldout_donors_selected', 'gene'],
                                 ascending=[False, True])
           .groupby('gene', as_index=False)['n_heldout_donors_selected'].max()
           .nlargest(16, 'n_heldout_donors_selected')['gene'].tolist())
    if top:
        chart = (stability[stability.gene.isin(top)]
                 .pivot(index='gene', columns='strategy', values='selection_frequency')
                 .reindex(index=top, columns=list(STRATEGIES)).fillna(0))
        fig, ax = plt.subplots(figsize=(9, max(4.5, 0.34 * len(top))))
        img = ax.imshow(chart.to_numpy(), aspect='auto', vmin=0, vmax=1, cmap='Blues')
        ax.set(xticks=np.arange(len(chart.columns)), xticklabels=chart.columns,
               yticks=np.arange(len(chart.index)), yticklabels=chart.index,
               title='Gene selection frequency across held-out donors')
        fig.colorbar(img, ax=ax, label='Selection frequency')
        fig.tight_layout()
        fig.savefig(output/'gene_selection_stability.png', dpi=150)
        plt.close(fig)
    ifn_audit = []
    for donor in unique_donors:
        a = pred[(pred.donor == donor) & (pred.strategy == 'ctrl_full')].set_index('cell_id').sort_index()
        b = pred[(pred.donor == donor) & (pred.strategy == 'ctrl_no_ifn')].set_index('cell_id').sort_index()
        pa = prob[(prob.strategy == 'ctrl_full') & (prob.cell_id.isin(a.index))].set_index('cell_id').sort_index()
        pb = prob[(prob.strategy == 'ctrl_no_ifn') & (prob.cell_id.isin(b.index))].set_index('cell_id').sort_index()
        if not a.index.equals(b.index) or not pa.index.equals(pb.index):
            raise AssertionError('Comparing different test cells between A and B.')
        cols = [c for c in pa.columns if c.startswith('p::')]
        selected_a = chosen_table[(chosen_table.held_out_donor == donor) &
                                  (chosen_table.strategy == 'ctrl_full')]
        selected_b = chosen_table[(chosen_table.held_out_donor == donor) &
                                  (chosen_table.strategy == 'ctrl_no_ifn')]
        ifn_audit.append({'held_out_donor': donor,
                          'n_selected_ifn_ctrl_full': int(selected_a.predeclared_ifn_marker.sum()),
                          'same_selected_genes_A_B': bool(set(selected_a.gene) == set(selected_b.gene)),
                          'prediction_disagreements_A_B': int((a.prediction != b.prediction).sum()),
                          'max_absolute_probability_difference_A_B': float(
                              np.abs(pa[cols].to_numpy() - pb[cols].to_numpy()).max())})
    pd.DataFrame(ifn_audit).to_csv(output / 'ifn_selection_and_equivalence_audit.csv', index=False)

    summary = {
        'version': '0.8.0', 'analysis': 'donor_disjoint_predeclared_three_strategy_ifn_robustness',
        'source_file': source.name, 'input_sha256': _sha256(source),
        'demo_data': bool(all(str(cid).startswith('synthetic_') for cid in ids)),
        'n_cells': int(len(ids)), 'n_donors': len(unique_donors),
        'n_cell_types': int(len(np.unique(y))), 'n_input_genes': int(len(genes)),
        'ifn_marker_ablation_prespecified': list(ifn_genes),
        'ifn_markers_present_and_removed': excluded,
        'feature_audit': 'Training-only CV-selected full-training refit; for calibrated models, coefficients do not describe the calibration ensemble.',
        'ifn_ablation_equivalence_audit': ifn_audit,
        'strategies': STRATEGIES, 'mixed_training_budget': 'Matched to CTRL-only number of cells within each training donor and cell type',
        'models': list(models), 'folds': folds,
        'threshold': threshold, 'calibration': bool(calibration), 'seed': seed,
        'donor_mean_scores': {}, 'paired_donor_effects': {},
        'limitations': [
            'Small set of donors: confidence intervals are descriptive, not causal evidence.',
            'Donor pairs are matched; CTRL and STIM cells are NOT identical paired cells.',
            'IFN ablation is a predeclared 8-gene set, not an exhaustive response-gene list.',
            'Selected features are obtained after refit on the training donors; feature frequencies across outer folds are not independent estimates.',
            'Reported logistic coefficients use standardized selected features, not per-gene causal effects.',
            'Model C uses STIM samples from other donors with a matched per-donor/per-class training-cell budget: this is domain-exposed, not strict zero-shot shift.',
            'Single-study dataset and upstream cell-type annotations; no independent external cohort.',
            'Input marker panel and normalization may use upstream preprocessing not controlled by this script.',
            'Evaluate accuracy, recall and calibration jointly; high accuracy can hide class-specific errors.',
        ],
    }
    for strategy in STRATEGIES:
        filtered = metrics[metrics.strategy == strategy]
        summary['donor_mean_scores'][strategy] = {
            c: {metric: float(filtered.loc[filtered.condition == c, metric].mean())
                for metric in ('macro_f1_fixed_classes', 'accuracy', 'brier', 'ece_10_bins', 'coverage')}
            for c in ('ctrl','stim')}
        summary['paired_donor_effects'][strategy] = {
            'shift_stim_minus_ctrl': _bootstrap_mean(paired[f'{strategy}_shift_stim_minus_ctrl'].to_numpy(), seed),
            'stim_gain_vs_ctrl_full': _bootstrap_mean(paired[f'{strategy}_stim_gain_vs_ctrl_full'].to_numpy(), seed),
            'ctrl_gain_vs_ctrl_full': _bootstrap_mean(paired[f'{strategy}_ctrl_gain_vs_ctrl_full'].to_numpy(), seed),
        }
    (output/'metrics.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    agg = metrics.groupby(['strategy','condition'], observed=True)['macro_f1_fixed_classes'].mean().unstack()
    fig, ax = plt.subplots(figsize=(8,5))
    for s in STRATEGIES:
        ax.plot([0,1], [agg.loc[s,'ctrl'], agg.loc[s,'stim']], 'o-', label=s)
    ax.set(xticks=[0,1], xticklabels=['CTRL','STIM'], ylim=(0,1.03),
           ylabel='Mean donor macro F1 (fixed classes)',
           title='Three predefined training strategies, held-out donors')
    ax.legend()
    fig.tight_layout(); fig.savefig(output/'strategy_condition_macro_f1.png',dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,5))
    for strategy in STRATEGIES:
        arr = paired[f'{strategy}_shift_stim_minus_ctrl'].to_numpy()
        ax.plot(np.arange(len(unique_donors)), arr, marker='o', label=strategy)
    ax.axhline(0, color='gray', ls='--', lw=1)
    ax.set(xticks=np.arange(len(unique_donors)), xticklabels=unique_donors,
           xlabel='Held-out donor', ylabel='STIM − CTRL macro F1',
           title='Robustness shift per held-out donor')
    ax.legend(); fig.tight_layout(); fig.savefig(output/'strategy_shifts_by_donor.png',dpi=160); plt.close(fig)
    return summary
