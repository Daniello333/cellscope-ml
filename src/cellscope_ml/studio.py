"""CellScope Studio v1.0: portable, non-executable models and reproducible inference.

For exploratory research. Not a diagnostic instrument or validated unknown-cell detector.
All model fitting and feature selection happen on training data; a donor-disjoint
holdout is evaluated separately before final refitting on the full training set.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal
import csv
import io
import json
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .core import split_data
from .feature_selection import NonconstantKBest

MODEL_FORMAT = 'cellscope-portable-logistic-v1'
MAX_UPLOAD_MB = 120
MAX_DENSE_VALUES = 12_000_000
RESERVED = {
    'cell_id', 'cell_type', 'donor', 'condition', 'study', 'batch', 'replicate',
    'patient_id', 'sample_id', 'tissue', 'label', 'truth', 'prediction',
    'n_counts', 'n_genes', 'pct_mito', 'total_counts', 'n_genes_by_counts',
    'louvain', 'leiden', 'cluster', 'cluster_id', 'celltype', 'orig.ident',
    'pct_counts_mt', 'sample', 'n_umis', 'total_counts_mt',
    'detected_genes', 'mito_pct', 'pass_qc', 'library_size', 'umi_total',
}


@dataclass
class ExpressionData:
    expression: np.ndarray  # aligned, CP10K log1p or user-supplied same transformation
    genes: list[str]
    cell_ids: list[str]
    metadata: pd.DataFrame
    data_kind: str


def _numeric_dense(matrix, n_cols: int | None = None) -> np.ndarray:
    nrows, nfeatures = matrix.shape
    if nrows <= 0 or nfeatures <= 0:
        raise ValueError('Pusta macierz ekspresji.')
    if n_cols is not None:
        nfeatures = n_cols
    if nrows * nfeatures > MAX_DENSE_VALUES:
        raise ValueError('Macierz zbyt duża do przetworzenia w pamięci. Wybierz podzbiór komórek/genów.')
    if hasattr(matrix, 'toarray'):
        matrix = matrix.toarray()
    X = np.asarray(matrix, dtype=np.float64)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError('Macierz musi zawierać wyłącznie skończone liczby.')
    return X


def _normalise(X: np.ndarray, totals: np.ndarray) -> np.ndarray:
    if np.any(X < 0) or not np.isfinite(X).all():
        raise ValueError('Dane surowe muszą zawierać nieujemne, skończone zliczenia.')
    if not np.isfinite(totals).all() or (totals <= 0).any() or (totals < X.sum(axis=1)).any():
        raise ValueError('Nieprawidłowe sumy UMI: muszą obejmować wszystkie geny i być > 0.')
    return np.log1p(X / totals[:, None] * 10000.0).astype(np.float64)


def _validate_ids(ids: list[str]):
    if len(set(ids)) != len(ids) or any(not x.strip() for x in ids):
        raise ValueError('Identyfikatory cell_id muszą być niepuste i unikalne.')


def read_csv_bytes(blob: bytes, *, mode: Literal['processed', 'counts'] = 'processed',
                   required_genes: list[str] | None = None,
                   full_transcriptome: bool = False) -> ExpressionData:
    """Read wide CSV of cells x genes. Raw-count panel needs a total_counts column.

    `required_genes` orders/selects genes for inference; all-gene total counts are
    computed *before* subsetting, preventing denominator errors for raw counts.
    """
    if len(blob) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f'Przekroczono limit pliku {MAX_UPLOAD_MB} MB.')
    try:
        header = next(csv.reader(io.StringIO(blob.decode('utf-8-sig'))))
    except (UnicodeDecodeError, StopIteration, csv.Error) as e:
        raise ValueError('Plik CSV musi mieć nagłówek w UTF-8.') from e
    if len(header) != len(set(header)):
        raise ValueError('W pliku CSV są zduplikowane nazwy kolumn.')
    metadata_dtypes = {key: 'string' for key in ('cell_id', 'donor', 'cell_type', 'condition', 'sample_id', 'patient_id', 'study', 'batch') if key in header}
    frame = pd.read_csv(io.BytesIO(blob), low_memory=False, dtype=metadata_dtypes)
    if len(frame) < 1:
        raise ValueError('Plik nie zawiera komórek.')
    ids = frame['cell_id'].astype(str).tolist() if 'cell_id' in frame else [f'cell_{i}' for i in range(len(frame))]
    _validate_ids(ids)
    gene_cols = [c for c in frame if c not in RESERVED and pd.api.types.is_numeric_dtype(frame[c])]
    if not gene_cols:
        raise ValueError('Brak numerycznych kolumn genów. Użyj szerokiego CSV: wiersze=komórki, kolumny=geny.')
    if required_genes is not None:
        missing = [g for g in required_genes if g not in gene_cols]
        if missing:
            raise ValueError(f'Brakuje {len(missing)} genów wybranych przez model: {missing[:8]}. Nie wypełniamy ich zerami.')
        selected = list(required_genes)
    else:
        selected = gene_cols
    X = _numeric_dense(frame.loc[:, selected].to_numpy(), len(selected))
    if mode == 'counts':
        if 'total_counts' in frame:
            totals = pd.to_numeric(frame['total_counts'], errors='coerce').to_numpy(dtype=float)
        elif full_transcriptome:
            # Raw counts are only safely normalisable if ALL assayed genes are in CSV.
            totals = _numeric_dense(frame.loc[:, gene_cols].to_numpy()).sum(axis=1)
        else:
            raise ValueError('CSV z raw counts wymaga total_counts z pełnej macierzy albo świadomego potwierdzenia, że CSV zawiera WSZYSTKIE geny.')
        X = _normalise(X, totals)
    elif mode == 'processed':
        if (X < 0).any():
            raise ValueError('Dane processed powinny być log1p(CP10K) i nieujemne; skalowane wartości z ujemnymi liczbami nie są zgodne.')
    else:
        raise ValueError('Nieobsługiwany tryb danych.')
    return ExpressionData(X, selected, ids, frame[list(c for c in frame if c in RESERVED)].copy(), mode)


def read_h5ad_bytes(blob: bytes, *, mode: Literal['processed','counts'] = 'processed',
                    required_genes: list[str] | None = None) -> ExpressionData:
    if len(blob) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f'Przekroczono limit pliku {MAX_UPLOAD_MB} MB.')
    try:
        import anndata as ad
    except ImportError as e:
        raise ImportError('Do plików .h5ad zainstaluj cellscope-ml[app].') from e
    with tempfile.TemporaryDirectory(prefix='cellscope_') as directory:
        path = Path(directory)/'uploaded.h5ad'
        path.write_bytes(blob)
        adata = ad.read_h5ad(path)
    genes = adata.var_names.astype(str).tolist()
    ids = adata.obs_names.astype(str).tolist()
    _validate_ids(ids)
    if len(set(genes)) != len(genes):
        raise ValueError('Powtórzone identyfikatory genów w .var_names.')
    if required_genes is None:
        selected = genes
    else:
        missing = [g for g in required_genes if g not in genes]
        if missing:
            raise ValueError(f'Brakuje {len(missing)} genów wybranych przez model: {missing[:8]}.')
        selected = list(required_genes)
    indices = pd.Index(genes).get_indexer(selected)
    if adata.n_obs * len(selected) > MAX_DENSE_VALUES:
        raise ValueError('Zbyt duża macierz po wybraniu genów. Ogranicz liczbę komórek.')
    X = _numeric_dense(adata.X[:, indices])
    if mode == 'counts':
        if hasattr(adata.X, 'sum'):
            totals = np.asarray(adata.X.sum(axis=1)).reshape(-1).astype(float)
        else:
            totals = np.asarray(adata.X).sum(axis=1).astype(float)
        X = _normalise(X, totals)
    elif mode == 'processed':
        if (X < 0).any():
            raise ValueError('Macierz .X zawiera wartości ujemne: prawdopodobnie jest skalowana. Wymagamy log1p(CP10K) lub surowych zliczeń.')
    else:
        raise ValueError('Nieobsługiwany tryb danych.')
    metadata = adata.obs.copy()
    metadata['cell_id'] = ids
    return ExpressionData(X, selected, ids, metadata, mode)


def read_uploaded(blob: bytes, name: str, *, mode='processed', required_genes=None,
                  full_transcriptome=False) -> ExpressionData:
    suffix = Path(name).suffix.lower()
    if suffix == '.csv':
        return read_csv_bytes(blob, mode=mode, required_genes=required_genes,
                              full_transcriptome=full_transcriptome)
    if suffix == '.h5ad':
        return read_h5ad_bytes(blob, mode=mode, required_genes=required_genes)
    raise ValueError('Obsługiwane formaty to .csv i .h5ad.')


def _pipeline(k: int, seed: int) -> Pipeline:
    return Pipeline([
        ('select', NonconstantKBest(k=k)),
        ('scale', StandardScaler()),
        ('classify', LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000,
                                        random_state=seed)),
    ])


def _export_portable(model: Pipeline, genes: list[str], extra: dict) -> dict:
    select = model.named_steps['select']
    scaler = model.named_steps['scale']
    lr = model.named_steps['classify']
    selected = np.asarray(genes)[select.get_support()].tolist()
    return {
        'format': MODEL_FORMAT,
        'input_normalization': 'log1p(10000 * gene_UMI / all_gene_UMI_total)',
        'selected_genes': selected,
        'classes': lr.classes_.astype(str).tolist(),
        'scaler_mean': scaler.mean_.astype(float).tolist(),
        'scaler_scale': scaler.scale_.astype(float).tolist(),
        'coefficients': lr.coef_.astype(float).tolist(),
        'intercept': lr.intercept_.astype(float).tolist(),
        'metadata': extra,
    }


def validate_model(obj: dict) -> dict:
    if not isinstance(obj, dict) or obj.get('format') != MODEL_FORMAT:
        raise ValueError('Nieobsługiwany format modelu.')
    genes = obj.get('selected_genes')
    labels = obj.get('classes')
    if not isinstance(genes, list) or not isinstance(labels, list) or not 2 <= len(labels) <= 100:
        raise ValueError('Nieprawidłowe nazwy genów lub klas.')
    if not (0 < len(genes) <= 5000) or len(set(genes)) != len(genes) or len(set(labels)) != len(labels):
        raise ValueError('Powtórzone lub nieprawidłowe nazwy genów/klas.')
    if not all(isinstance(x, str) and 0 < len(x) <= 128 for x in genes + labels):
        raise ValueError('Nieprawidłowe nazwy.')
    n = len(genes)
    p = len(labels)
    means = np.asarray(obj.get('scaler_mean'), dtype=float)
    scales = np.asarray(obj.get('scaler_scale'), dtype=float)
    weights = np.asarray(obj.get('coefficients'), dtype=float)
    offsets = np.asarray(obj.get('intercept'), dtype=float)
    if means.shape != (n,) or scales.shape != (n,) or weights.shape != (1 if p == 2 else p, n) or offsets.shape != (1 if p == 2 else p,):
        raise ValueError('Nieprawidłowe wymiary modelu.')
    if not all(np.isfinite(x).all() for x in (means, scales, weights, offsets)) or (scales <= 0).any():
        raise ValueError('Nieprawidłowe parametry numeryczne modelu.')
    if obj.get('input_normalization') != 'log1p(10000 * gene_UMI / all_gene_UMI_total)':
        raise ValueError('Niezgodny preprocessing.')
    return obj


def model_from_json(blob: bytes) -> dict:
    if len(blob) > 4_000_000:
        raise ValueError('Plik modelu jest zbyt duży.')
    try:
        obj = json.loads(blob)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError('Niepoprawny plik JSON modelu.') from exc
    return validate_model(obj)


def model_to_json(model: dict) -> bytes:
    validate_model(model)
    return json.dumps(model, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')


def predict_portable(model: dict, data: ExpressionData, threshold: float = 0.65) -> pd.DataFrame:
    validate_model(model)
    if not 0 <= threshold <= 1:
        raise ValueError('Próg musi należeć do [0,1].')
    genes = model['selected_genes']
    positions = pd.Index(data.genes).get_indexer(genes)
    if (positions < 0).any():
        missing = [genes[i] for i,p in enumerate(positions) if p < 0]
        raise ValueError(f'W danych brakuje wymaganych genów: {missing[:8]}')
    X = data.expression[:, positions].astype(float)
    standardized = (X - np.asarray(model['scaler_mean'])) / np.asarray(model['scaler_scale'])
    decision = standardized @ np.asarray(model['coefficients']).T + np.asarray(model['intercept'])
    if len(model['classes']) == 2:
        p = expit(decision.reshape(-1))
        proba = np.column_stack((1 - p, p))
    else:
        proba = softmax(decision, axis=1)
    labels = np.asarray(model['classes'])
    indices = np.argmax(proba, axis=1)
    conf = np.max(proba, axis=1)
    predictions = pd.DataFrame({
        'cell_id': data.cell_ids,
        'predicted_cell_type': labels[indices],
        'confidence': conf,
        'status': np.where(conf >= threshold, 'accepted', 'uncertain'),
    })
    for j, cls in enumerate(labels):
        predictions[f'p::{cls}'] = proba[:, j]
    return predictions


def fit_portable(data: ExpressionData, *, label='cell_type', group='donor',
                 n_genes=50, seed=42) -> tuple[dict, dict, pd.DataFrame]:
    if label not in data.metadata.columns:
        raise ValueError(f'Brakuje kolumny etykiet: {label}.')
    if group and group not in data.metadata.columns:
        raise ValueError(f'Brakuje kolumny dawców/grup: {group}.')
    raw_labels = data.metadata[label]
    if raw_labels.isna().any():
        raise ValueError('Brakujące etykiety komórek w treningu.')
    y = raw_labels.astype(str).to_numpy()
    groups = None
    if group:
        if data.metadata[group].isna().any():
            raise ValueError('Brakujące identyfikatory dawców.')
        groups = data.metadata[group].astype(str).to_numpy()
    if len(set(y)) < 2:
        raise ValueError('Do treningu potrzebne są co najmniej 2 klasy.')
    if not 1 <= n_genes <= len(data.genes):
        raise ValueError('Wymagana liczba genów jest poza zakresem.')
    idx_tr, idx_te = split_data(y, groups, test_fraction=0.25, seed=seed)
    evaluation_model = _pipeline(n_genes, seed)
    evaluation_model.fit(data.expression[idx_tr], y[idx_tr])
    te_pred = evaluation_model.predict(data.expression[idx_te])
    test_proba = evaluation_model.predict_proba(data.expression[idx_te])
    test_output = pd.DataFrame({
        'cell_id': np.asarray(data.cell_ids)[idx_te], 'true_cell_type': y[idx_te],
        'predicted_cell_type': te_pred, 'confidence': test_proba.max(axis=1),
    })
    report = {
        'dataset_type': data.data_kind,
        'n_cells': len(y),
        'n_genes_in_input': len(data.genes),
        'n_genes_selected': n_genes,
        'n_classes': len(set(y)),
        'classes': sorted(set(y)),
        'group_column': group,
        'split_strategy': 'donor_disjoint_holdout' if group else 'stratified_cell_holdout',
        'n_train': len(idx_tr),
        'n_holdout': len(idx_te),
        'holdout_accuracy': float(accuracy_score(y[idx_te], te_pred)),
        'holdout_macro_f1': float(f1_score(y[idx_te], te_pred, labels=sorted(set(y)), average='macro', zero_division=0)),
        'holdout_balanced_accuracy': float(balanced_accuracy_score(y[idx_te], te_pred)),
        'train_groups': sorted(set(groups[idx_tr])) if groups is not None else None,
        'holdout_groups': sorted(set(groups[idx_te])) if groups is not None else None,
        'warning': 'A single holdout estimate; final model is refit on all cells. No clinical use. No verified unknown-type detection.',
    }
    if groups is not None and set(groups[idx_tr]) & set(groups[idx_te]):
        raise AssertionError('Donor leakage detected.')
    final_model = _pipeline(n_genes, seed)
    final_model.fit(data.expression, y)
    portable = _export_portable(final_model, data.genes, {
        'training_cells': len(y), 'training_groups': len(set(groups)) if groups is not None else None,
        'training_input_kind': data.data_kind, 'n_genes_in_training': len(data.genes),
        'holdout_report': report, 'research_only': True,
        'note': 'Model refit on all training cells; held-out metrics describe a different fitted model.',
    })
    validate_model(portable)
    return portable, report, test_output


def report_predictions(predictions: pd.DataFrame, *, known_labels: list[str],
                       reference: list[str] | None = None) -> dict:
    summary = {
        'n_cells': len(predictions),
        'n_accepted': int((predictions.status == 'accepted').sum()),
        'n_uncertain': int((predictions.status == 'uncertain').sum()),
        'mean_confidence': float(predictions.confidence.mean()),
        'prediction_counts': {str(k): int(v) for k,v in predictions.predicted_cell_type.value_counts().items()},
        'caveat': 'Uncertain is not verified unknown. A closed-set classifier always assigns one of its training classes.',
    }
    if reference is not None:
        ref = np.asarray(reference, dtype=str)
        if len(ref) != len(predictions):
            raise ValueError('Wrong number of reference labels.')
        keep = np.isin(ref, known_labels)
        summary['known_evaluated'] = int(keep.sum())
        summary['unseen_reference_excluded'] = int((~keep).sum())
        if keep.any():
            pred = predictions.predicted_cell_type.to_numpy()[keep]
            summary['known_accuracy'] = float(accuracy_score(ref[keep], pred))
            summary['known_macro_f1'] = float(f1_score(ref[keep], pred, labels=known_labels,
                                                        average='macro', zero_division=0))
    return summary


def results_zip(predictions: pd.DataFrame, summary: dict, model: dict,
                *, include_model: bool = False) -> bytes:
    import zipfile
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('predictions.csv', predictions.to_csv(index=False))
        archive.writestr('summary.json', json.dumps(summary, indent=2, ensure_ascii=False))
        archive.writestr('selected_genes.csv', pd.DataFrame({'gene': model['selected_genes']}).to_csv(index=False))
        markdown = ('# CellScope ML — research report\n\n'
                    f"Cells: {summary['n_cells']}  \nAccepted: {summary['n_accepted']}  \n"
                    f"Uncertain: {summary['n_uncertain']}  \n\n"
                    '**Interpretation:** this is a *closed-set* cell-type classifier. '
                    'A low-confidence flag does not establish an unknown biological cell type. '
                    'Reference annotations, if supplied, may not represent independent ground truth.\n')
        archive.writestr('REPORT.md', markdown)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(predictions.confidence, bins=20)
        ax.set(xlabel='Maximum class probability (not calibrated)', ylabel='Cells', title='Confidence distribution')
        fig.tight_layout()
        png = io.BytesIO(); fig.savefig(png, format='png', dpi=140); plt.close(fig)
        archive.writestr('confidence_histogram.png', png.getvalue())
        if include_model:
            archive.writestr('model.cellscope.json', model_to_json(model))
    return buffer.getvalue()
