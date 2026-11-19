"""Reproducible, resource-bounded Kang 2018 data preparation and audit.

Only per-cell operations on raw counts are performed before the donor split;
no variable-gene ranking, PCA, scaling across cells or supervised feature
selection is performed in this module. The a-priori marker list is a biological
prior, so this is a restricted marker-panel benchmark, not unbiased discovery.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import accuracy_score, f1_score, recall_score

# Canonical, processed Kang H5AD mirror used in the scverse/pertpy ecosystem.
# Data originally published in Kang et al. 2018, GEO GSE96583.
KANG_URL = 'https://ndownloader.figshare.com/files/34464122'
TYPES = ('B cells', 'CD4 T cells', 'CD14+ Monocytes', 'NK cells')
# Pre-declared, immune-related genes chosen from published marker biology, not
# selected using held-out donor outcomes. Include broader immune pathways.
MARKERS = tuple(dict.fromkeys('''
CD79A CD79B MS4A1 CD19 CD22 CD37 CD74 BANK1 BLK BLNK CD83 HLA-DRA
HLA-DRB1 HLA-DPA1 HLA-DPB1 HLA-DQA1 HLA-DQB1 HLA-DMA CD40 IGHM
IGHG1 IGKC JCHAIN TCL1A CD24 CD27 CD38 CXCR5 PAX5 SPIB
CD3D CD3E CD3G TRAC TRBC1 TRBC2 CD4 CD8A CD8B LTB IL7R CCR7
LEF1 TCF7 SELL CD2 CD5 CD6 CD7 LAT TRAT1 LCK IL32 MALAT1
FOXP3 IL2RA CTLA4 IKZF2 TIGIT TNFRSF4 TNFRSF18 PDCD1 ICOS
NKG7 GNLY GZMA GZMB GZMH GZMK PRF1 CST7 FGFBP2 KLRD1 KLRB1
KLRF1 KLRC1 NCR1 FCGR3A TYROBP HCST XCL1 XCL2 CCL5 CTSW
LYZ S100A8 S100A9 S100A12 LST1 FCN1 CD14 CTSS CST3 LGALS3
FCER1G MS4A7 AIF1 CYBB MNDA FCGR1A CSF1R SPI1 CEBPB CEBPD
CD68 ITGAM ITGAX CD163 CCL2 CCL3 CCL4 IL1B IL6 TNF CXCL8
IFI6 IFI27 IFI44 IFI44L IFIT1 IFIT2 IFIT3 ISG15 MX1 MX2
OAS1 OAS2 OAS3 STAT1 STAT2 IRF1 IRF7 IRF9 IFITM1 IFITM3
GAPDH ACTB B2M RPLP0 RPS18 EEF1A1 PTPRC PECAM1 KLF2 JUN
FOS DUSP1 SOCS1 SOCS3 BCL2 MCL1 FAS CD69 CXCR4 CXCL10
'''.split()))


def download_kang(destination: str | Path, *, max_bytes: int = 1_500_000_000) -> Path:
    """Download to a temporary file then atomically rename (reuse cache)."""
    path = Path(destination)
    if path.is_file() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    try:
        with urlopen(KANG_URL, timeout=90) as response, tmp.open('wb') as fd:
            total = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError('Download exceeds the configured size limit.')
                fd.write(chunk)
        if total < 1024:
            raise ValueError('Downloaded file is unexpectedly small.')
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return path


def _select_cells(obs: pd.DataFrame, *, condition: str, cell_types: tuple[str, ...],
                  max_per_donor: int, seed: int) -> np.ndarray:
    required = ('replicate', 'label', 'cell_type')
    missing = [key for key in required if key not in obs]
    if missing:
        raise ValueError(f'Missing Kang metadata: {missing}; expected replicate, label, cell_type.')
    if max_per_donor < 1:
        raise ValueError('--max-per-donor must be >= 1')
    frame = obs.loc[:, required].copy()
    if frame.isna().any().any():
        raise ValueError('Missing donor, condition or cell-type annotation.')
    if condition != 'all' and condition not in set(frame['label'].astype(str)):
        raise ValueError(f'Unknown condition {condition}. Present: {sorted(frame.label.unique())}')
    valid = frame['cell_type'].astype(str).isin(cell_types)
    if condition != 'all':
        valid &= frame['label'].astype(str).eq(condition)
    eligible = np.flatnonzero(valid.to_numpy())
    if len(eligible) == 0:
        raise ValueError('No matching cells for selected condition and cell types.')
    if frame.iloc[eligible]['replicate'].nunique() < 4:
        raise ValueError('Fewer than four donors after filtering; cannot run grouped nested CV.')
    rng = np.random.default_rng(seed)
    result = []
    # For condition='all', sample INDEPENDENTLY within each donor x condition;
    # otherwise the ctrl/stim comparison may be unbalanced by random sampling.
    # Within each group, sampling does not use cell-type labels.
    group_columns = ['replicate', 'label'] if condition == 'all' else ['replicate']
    for _, positions in frame.iloc[eligible].groupby(group_columns, observed=True).indices.items():
        pos = eligible[positions]
        keep = rng.choice(pos, size=min(len(pos), max_per_donor), replace=False)
        result.extend(keep.tolist())
    return np.array(sorted(result), dtype=np.int64)


def _find_marker_indices(gene_names, *, min_markers: int = 20):
    names = [str(x) for x in gene_names]
    lookup = {}
    for i, name in enumerate(names):
        # Also tolerate e.g. SYMBOL_ENSG... feature names.
        key = name.split('_ENSG')[0].upper()
        if key not in lookup:
            lookup[key] = i
    present = [(gene, lookup[gene]) for gene in MARKERS if gene in lookup]
    if len(present) < min_markers:
        raise ValueError(f'Only {len(present)} predefined markers found (<{min_markers}). '
                         'Check whether var_names contain HGNC gene symbols.')
    return [gene for gene, _ in present], np.array([idx for _, idx in present], dtype=np.int64)


def _qc_normalize_rows(block, gene_positions, mt_positions):
    """Return selected normalized marker matrix and QC metrics, full-transcriptome denominator."""
    if sparse.issparse(block):
        arr = block.tocsr()
        vals = arr.data
        total = np.asarray(arr.sum(axis=1)).ravel()
        n_genes = np.asarray(arr.getnnz(axis=1)).ravel()
        mitochondrial = np.asarray(arr[:, mt_positions].sum(axis=1)).ravel() if len(mt_positions) else np.zeros(len(total))
        genes = arr[:, gene_positions].toarray().astype(np.float32)
    else:
        arr = np.asarray(block)
        vals = arr
        if arr.ndim != 2:
            raise ValueError('Expression block must be 2D.')
        total = arr.sum(axis=1)
        n_genes = np.count_nonzero(arr, axis=1)
        mitochondrial = arr[:, mt_positions].sum(axis=1) if len(mt_positions) else np.zeros(len(total))
        genes = arr[:, gene_positions].astype(np.float32)
    if not np.isfinite(vals).all() or np.any(vals < 0) or not np.allclose(vals, np.rint(vals), atol=1e-4):
        raise ValueError('Source matrix is not RAW nonnegative integer counts. '
                         'Use an H5AD containing raw counts in .X or a --layer with counts.')
    pct_mito = np.divide(mitochondrial * 100.0, total, out=np.zeros_like(total, dtype=np.float64), where=total > 0)
    normalized = np.log1p(np.divide(genes * 10000.0, total[:, None],
                                     out=np.zeros_like(genes), where=total[:, None] > 0)).astype(np.float32)
    return normalized, np.asarray(total), np.asarray(n_genes), np.asarray(pct_mito)


def prepare_kang_adata(adata, destination: str | Path, *, condition: str = 'ctrl',
                       max_per_donor: int = 300, seed: int = 42,
                       min_genes: int = 200, max_mito_pct: float = 20.0,
                       layer: str | None = None, batch_size: int = 48,
                       min_markers: int = 20) -> dict:
    """Works with backed AnnData; reads only selected rows in small batches."""
    if min_genes < 0 or not 0 <= max_mito_pct <= 100 or batch_size < 1:
        raise ValueError('Invalid QC or batch-size settings.')
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=True)
    obs = adata.obs
    sampled_indices = _select_cells(obs, condition=condition, cell_types=TYPES,
                                    max_per_donor=max_per_donor, seed=seed)
    features, gene_idx = _find_marker_indices(adata.var_names, min_markers=min_markers)
    mito_idx = np.array([i for i, name in enumerate(adata.var_names)
                         if str(name).upper().startswith('MT-')], dtype=np.int64)
    source_matrix = adata.layers[layer] if layer else adata.X
    kept_rows, qc_rows = [], []
    for start in range(0, len(sampled_indices), batch_size):
        ids = sampled_indices[start:start + batch_size]
        block = source_matrix[ids, :]
        normalized, totals, expressed, mito = _qc_normalize_rows(block, gene_idx, mito_idx)
        info = obs.iloc[ids]
        pass_qc = ((expressed >= min_genes) & (totals > 0) & (mito <= max_mito_pct))
        for j, i in enumerate(ids):
            qc_rows.append({'cell_id': str(adata.obs_names[i]),
                            'donor': str(info['replicate'].iloc[j]),
                            'condition': str(info['label'].iloc[j]),
                            'cell_type': str(info['cell_type'].iloc[j]),
                            'total_counts': float(totals[j]), 'detected_genes': int(expressed[j]),
                            'mito_pct': float(mito[j]), 'pass_qc': bool(pass_qc[j])})
        for j in np.flatnonzero(pass_qc):
            row = {'cell_id': str(adata.obs_names[ids[j]]),
                   'donor': str(info['replicate'].iloc[j]),
                   'cell_type': str(info['cell_type'].iloc[j]),
                   'condition': str(info['label'].iloc[j])}
            row.update(zip(features, (float(x) for x in normalized[j])))
            kept_rows.append(row)
    selected = pd.DataFrame(kept_rows)
    qc_table = pd.DataFrame(qc_rows)
    if len(selected) < 30 or selected['donor'].nunique() < 4 or selected['cell_type'].nunique() < 2:
        raise ValueError('After QC too few cells, donors, or classes; adjust limits and inspect QC.')
    if selected['cell_id'].duplicated().any():
        raise ValueError('Cell identifiers are not unique.')
    selected.to_csv(out / 'kang_prepared.csv', index=False)
    qc_table.to_csv(out / 'qc_per_cell.csv', index=False)
    size_table = (selected.groupby(['donor', 'condition', 'cell_type'], observed=True)
                  .size().rename('cells').reset_index())
    size_table.to_csv(out / 'donor_condition_celltype_counts.csv', index=False)
    summary = {'dataset': 'Kang et al. 2018 (GSE96583), processed AnnData source',
               'source_url': KANG_URL, 'condition': condition,
               'selected_cell_types': list(TYPES), 'selection': ('uniform-within-donor-and-condition_after_fixed_cell_type_filter'
                             if condition == 'all' else 'uniform-within-donor_after_fixed_cell_type_filter'),
               'max_per_donor_per_condition_before_qc': max_per_donor, 'seed': seed,
               'cells_sampled_before_qc': int(len(sampled_indices)),
               'cells_after_qc': int(len(selected)), 'n_donors': int(selected.donor.nunique()),
               'n_cell_types': int(selected.cell_type.nunique()),
               'n_markers': len(features), 'markers': features,
               'min_genes_per_cell': min_genes, 'max_mito_pct': max_mito_pct,
               'mitochondrial_genes_in_source': int(len(mito_idx)),
               'matrix_used': f'layers[{layer}]' if layer else 'X',
               'normalization': 'per-cell log1p(10000 * marker_count / all_gene_UMI_total)',
               'unsupervised_feature_filter': 'none',
               'feature_selection_note': 'A priori immune marker panel, not selected from labels or held-out donors.',
               'scope_note': 'Closed-set four-cell-type benchmark; excluded classes cannot be detected.',
               'qc_note': ('QC on raw full-transcriptome totals; only sampled cells evaluated. '
                           'If mitochondrial_genes_in_source=0, mitochondrial QC WAS NOT evaluated.'),
               'source_provenance_note': 'Processed annotated public object; original annotation/QC may be derived from full dataset.',
               'leakage_note': 'Within-model training-only feature selection is done by donor-eval. Source annotations may have their own provenance.'}
    (out / 'manifest.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    return summary


def prepare_kang_file(input_path: str | Path, out: str | Path, **kwargs) -> dict:
    try:
        import anndata as ad
    except ImportError as exc:
        raise RuntimeError('Install AnnData: pip install -e ".[h5ad,test]"') from exc
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f'{path} not found; use --download or supply --input.')
    data = ad.read_h5ad(path, backed='r')
    try:
        return prepare_kang_adata(data, out, **kwargs)
    finally:
        if getattr(data, 'file', None) is not None:
            data.file.close()


def audit_kang_results(prepared_path: str | Path, results_path: str | Path,
                       out: str | Path) -> dict:
    """Verify predictions against input metadata; donor-level class diagnostics."""
    source = pd.read_csv(prepared_path, usecols=['cell_id', 'cell_type', 'donor', 'condition'])
    preds = pd.read_csv(Path(results_path) / 'donor_predictions.csv')
    for df, label in [(source, 'input'), (preds, 'predictions')]:
        if df.cell_id.isna().any() or df.cell_id.duplicated().any():
            raise ValueError(f'{label}: non-unique or missing cell_id')
    if len(preds) != len(source) or set(preds.cell_id) != set(source.cell_id):
        raise ValueError('Predictions do not cover precisely all source cells.')
    joined = preds.merge(source, on='cell_id', how='inner', validate='one_to_one')
    if (joined.held_out_donor.astype(str) != joined.donor.astype(str)).any():
        raise ValueError('Held-out donor does not match source donor for at least one cell.')
    if (joined.truth.astype(str) != joined.cell_type.astype(str)).any():
        raise ValueError('Ground-truth labels differ between source and predictions.')
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for (donor, cell_type), frame in joined.groupby(['donor', 'cell_type'], observed=True):
        n = len(frame)
        rows.append({'donor': donor, 'cell_type': cell_type, 'n_test': n,
                     'recall': float((frame.prediction == frame.truth).mean()),
                     'accepted_fraction': float((frame.status == 'accepted').mean())})
    pd.DataFrame(rows).to_csv(output / 'per_donor_celltype_recall.csv', index=False)
    conditions = []
    for (donor, cond), frame in joined.groupby(['donor', 'condition'], observed=True):
        conditions.append({'donor': donor, 'condition': cond, 'n_test': len(frame),
                           'accuracy': float(accuracy_score(frame.truth, frame.prediction)),
                           'macro_f1': float(f1_score(frame.truth, frame.prediction,
                                                       average='macro', zero_division=0))})
    pd.DataFrame(conditions).to_csv(output / 'per_donor_condition_metrics.csv', index=False)
    summary = {'verified_n_cells': len(joined), 'verified_n_donors': int(joined.donor.nunique()),
               'verified_n_cell_types': int(joined.cell_type.nunique()),
               'pooled_accuracy': float(accuracy_score(joined.truth, joined.prediction)),
               'pooled_macro_f1': float(f1_score(joined.truth, joined.prediction,
                                                average='macro', zero_division=0)),
               'known_in_training_fraction': float(joined.true_type_known_in_training.map(
                   lambda v: str(v).lower() == 'true').mean()),
               'donor_alignment_verified': True,
               'note': 'Verifies exported metadata/predictions, not all internal training steps.'}
    (output / 'audit.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary
