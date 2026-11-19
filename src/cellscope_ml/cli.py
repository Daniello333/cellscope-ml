"""Command-line interface for CellScope ML."""
import argparse
import json
from pathlib import Path

from .core import make_synthetic_demo, predict, train
from .qc import quality_control


def parser():
    p = argparse.ArgumentParser(prog="cellscope", description="CellScope ML — scRNA-seq cell type classifier")
    sub = p.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Generate synthetic demo data and train grouped baseline")
    demo.add_argument("--out", default="demo_results")
    demo_pbmc = sub.add_parser("demo-pbmc", help="Train on Scanpy's processed PBMC example (no donor holdout)")
    demo_pbmc.add_argument("--out", default="pbmc_results")
    tr = sub.add_parser("train", help="Train from CSV or .h5ad")
    tr.add_argument("--input", required=True)
    tr.add_argument("--out", default="results")
    tr.add_argument("--label", default="cell_type")
    tr.add_argument("--group", default=None, help="e.g., donor; recommended on real data")
    tr.add_argument("--input-scale", choices=["processed", "counts"], default="processed")
    tr.add_argument("--n-genes", type=int, default=100)
    tr.add_argument("--test-fraction", type=float, default=0.25)
    tr.add_argument("--threshold", type=float, default=0.65)
    tr.add_argument("--seed", type=int, default=42)
    bm = sub.add_parser("benchmark", help="Compare ML classifiers and calibrate using training-only CV")
    bm.add_argument("--input", required=True, help="Annotated .csv or .h5ad")
    bm.add_argument("--out", default="benchmark_results")
    bm.add_argument("--label", default="cell_type")
    bm.add_argument("--group", default=None, help="Donor/study metadata to hold out whole groups")
    bm.add_argument("--input-scale", choices=["processed", "counts"], default="processed")
    bm.add_argument("--n-genes", type=int, default=100)
    bm.add_argument("--test-fraction", type=float, default=0.25)
    bm.add_argument("--threshold", type=float, default=0.65)
    bm.add_argument("--folds", type=int, default=3)
    bm.add_argument("--seed", type=int, default=42)
    bm.add_argument("--models", nargs="+", choices=["logistic", "forest", "histgrad"],
                    default=["logistic", "forest"])
    bm.add_argument("--no-calibration", action="store_true")
    donor = sub.add_parser('donor-eval', help='Leave-one-donor-out evaluation with training-only grouped CV')
    donor.add_argument('--input', default=None, help='Annotated CSV/.h5ad with donor metadata')
    donor.add_argument('--demo', action='store_true', help='Run on synthetic six-donor data (not biological validation)')
    donor.add_argument('--out', default='donor_v04_results')
    donor.add_argument('--label', default='cell_type')
    donor.add_argument('--group', default='donor', help='Genuine donor identifier in cell metadata')
    donor.add_argument('--input-scale', choices=['processed', 'counts'], default='processed')
    donor.add_argument('--n-genes', type=int, default=50)
    donor.add_argument('--threshold', type=float, default=0.65)
    donor.add_argument('--folds', type=int, default=3)
    donor.add_argument('--seed', type=int, default=42)
    donor.add_argument('--models', nargs='+', choices=['logistic', 'forest', 'histgrad'],
                       default=['logistic'])
    donor.add_argument('--no-calibration', action='store_true')
    kp = sub.add_parser('kang-prepare', help='Download (optional) and prepare real Kang 2018 PBMC donor benchmark')
    kp.add_argument('--input', default='data/kang_2018.h5ad')
    kp.add_argument('--download', action='store_true', help='Download known Kang H5AD mirror if not cached')
    kp.add_argument('--out', default='kang_v05_data')
    kp.add_argument('--condition', choices=['ctrl', 'stim', 'all'], default='ctrl')
    kp.add_argument('--max-per-donor', type=int, default=300)
    kp.add_argument('--seed', type=int, default=42)
    kp.add_argument('--min-genes', type=int, default=200)
    kp.add_argument('--max-mito-pct', type=float, default=20.0)
    kp.add_argument('--layer', default=None, help='Raw integer-count layer if .X is not raw counts')
    ka = sub.add_parser('kang-audit', help='Audit v0.5 real-data predictions against source metadata')
    ka.add_argument('--input', default='kang_v05_data/kang_prepared.csv')
    ka.add_argument('--results', default='kang_v05_results')
    ka.add_argument('--out', default='kang_v05_audit')
    shift = sub.add_parser('condition-shift', help='v0.6: train on other donors CTRL only, test ctrl/stim held-out donor')
    shift.add_argument('--input', default='kang_v06_data/kang_prepared.csv')
    shift.add_argument('--demo', action='store_true', help='Small SYNTHETIC technical smoke test, not biological validation')
    shift.add_argument('--out', default='kang_v06_shift_results')
    shift.add_argument('--label', default='cell_type')
    shift.add_argument('--group', default='donor')
    shift.add_argument('--condition-col', default='condition')
    shift.add_argument('--n-genes', type=int, default=50)
    shift.add_argument('--threshold', type=float, default=0.65)
    shift.add_argument('--folds', type=int, default=3)
    shift.add_argument('--seed', type=int, default=42)
    shift.add_argument('--models', nargs='+', choices=['logistic', 'forest', 'histgrad'], default=['logistic'])
    shift.add_argument('--no-calibration', action='store_true')
    robust = sub.add_parser('robustness', help='v0.8: compare CTRL-full, CTRL-no-IFN, CTRL+STIM on the same held-out donors')
    robust.add_argument('--input', default='kang_v06_data/kang_prepared.csv')
    robust.add_argument('--demo', action='store_true', help='Synthetic smoke test only (not a real biological result)')
    robust.add_argument('--out', default='kang_v07_results')
    robust.add_argument('--label', default='cell_type')
    robust.add_argument('--group', default='donor')
    robust.add_argument('--condition-col', default='condition')
    robust.add_argument('--n-genes', type=int, default=50)
    robust.add_argument('--threshold', type=float, default=0.65)
    robust.add_argument('--folds', type=int, default=3)
    robust.add_argument('--seed', type=int, default=42)
    robust.add_argument('--models', nargs='+', choices=['logistic', 'forest', 'histgrad'], default=['logistic'])
    robust.add_argument('--no-calibration', action='store_true')
    ia = sub.add_parser('ifn-audit', help='v0.8: matched gene-budget forced IFN vs excluded IFN, held-out donors')
    ia.add_argument('--input', default='kang_v06_data/kang_prepared.csv')
    ia.add_argument('--demo', action='store_true', help='SYNTHETIC smoke test only, not biological evidence')
    ia.add_argument('--out', default='kang_v08_ifn_audit')
    ia.add_argument('--label', default='cell_type')
    ia.add_argument('--group', default='donor')
    ia.add_argument('--condition-col', default='condition')
    ia.add_argument('--n-genes', type=int, default=50)
    ia.add_argument('--threshold', type=float, default=0.65)
    ia.add_argument('--folds', type=int, default=3)
    ia.add_argument('--seed', type=int, default=42)
    ia.add_argument('--no-calibration', action='store_true')

    xp = sub.add_parser('external-pbmc3k-prepare', help='v0.9: align 10x PBMC3k raw counts with separate cluster-based labels')
    xp.add_argument('--out', default='pbmc3k_v09_data')
    xp.add_argument('--raw-h5ad', default=None, help='Optional local raw PBMC3k AnnData; requires --labels-h5ad')
    xp.add_argument('--labels-h5ad', default=None, help='Optional local processed PBMC3k labels AnnData; requires --raw-h5ad')
    xp.add_argument('--min-genes', type=int, default=100)
    xv = sub.add_parser('external-validate', help='v0.9: train on Kang donors, test only on unrelated PBMC3k study')
    xv.add_argument('--train', required=True, help='Kang prepared CSV containing real donor and condition metadata')
    xv.add_argument('--external', default='pbmc3k_v09_data/pbmc3k_external.csv')
    xv.add_argument('--out', default='pbmc3k_v09_results')
    xv.add_argument('--train-condition', choices=['ctrl','all'], default='ctrl')
    xv.add_argument('--n-genes', type=int, default=50)
    xv.add_argument('--folds', type=int, default=3)
    xv.add_argument('--seed', type=int, default=42)
    xv.add_argument('--threshold', type=float, default=0.65)
    xv.add_argument('--min-feature-coverage', type=float, default=0.8)
    ud = sub.add_parser('unknown-detect', help='v0.9.1: known-only donor-CV thresholds and exploratory external unknown-class test')
    ud.add_argument('--train', required=True, help='Kang prepared CSV with real donor/condition metadata')
    ud.add_argument('--external', default='pbmc3k_v09_data/pbmc3k_external.csv')
    ud.add_argument('--out', default='pbmc3k_v091_unknown_results')
    ud.add_argument('--train-condition', choices=['ctrl','all'], default='ctrl')
    ud.add_argument('--n-genes', type=int, default=50)
    ud.add_argument('--folds', type=int, default=3)
    ud.add_argument('--seed', type=int, default=42)
    ud.add_argument('--known-retention', type=float, default=0.95,
                    help='Target OOF acceptance fraction for known Kang cells, not promised on PBMC3k')
    ud.add_argument('--min-feature-coverage', type=float, default=0.8)
    os = sub.add_parser('open-set', help='v0.9.2: compare 5 novelty detectors (PBMC3k exploratory only)')
    os.add_argument('--train', required=True, help='Kang prepared CSV with donor/condition metadata')
    os.add_argument('--external', required=True, help='External CSV containing cell IDs, study, labels and genes')
    os.add_argument('--out', default='pbmc3k_v092_results')
    os.add_argument('--train-condition', choices=['ctrl','all'], default='ctrl')
    os.add_argument('--n-genes', type=int, default=50)
    os.add_argument('--folds', type=int, default=3)
    os.add_argument('--seed', type=int, default=42)
    os.add_argument('--known-retention', type=float, default=0.95)
    os.add_argument('--neighbors', type=int, default=15)
    os.add_argument('--threshold-mode', choices=['global','predicted-class'], default='global')
    os.add_argument('--min-feature-coverage', type=float, default=0.8)
    pr = sub.add_parser("predict", help="Predict cell types for another gene-expression matrix")
    pr.add_argument("--input", required=True)
    pr.add_argument("--model", required=True)
    pr.add_argument("--out", default="predictions.csv")
    pr.add_argument("--threshold", type=float, default=None)
    qc = sub.add_parser("qc", help="Inspect and filter RAW nonnegative integer counts (.csv or .h5ad)")
    qc.add_argument("--input", required=True)
    qc.add_argument("--out", default="qc_results")
    qc.add_argument("--label", default=None, help="Metadata column containing the known cell type")
    qc.add_argument("--group", default=None, help="Metadata column indicating donor/study")
    qc.add_argument("--layer", default=None, help="Use a raw-count layer of .h5ad instead of .X")
    qc.add_argument("--mito-prefix", default="MT-", help="MT- for human, Mt- for mouse")
    qc.add_argument("--min-genes", type=int, default=0)
    qc.add_argument("--max-genes", type=int, default=None)
    qc.add_argument("--min-counts", type=int, default=0)
    qc.add_argument("--max-mito-pct", type=float, default=None)
    qc.add_argument("--min-cells-per-gene", type=int, default=0)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "demo":
        out = Path(args.out)
        source = make_synthetic_demo(out / "synthetic_cells.csv")
        report = train(source, out / "model_results", group="donor")
        print(f"Synthetic demo saved in {out.resolve()}")
        print(json.dumps({"test_macro_f1": report["test_macro_f1"], "split": report["split_strategy"]}, indent=2))
    elif args.command == "demo-pbmc":
        try:
            import scanpy as sc
        except ImportError as exc:
            raise SystemExit("Install Scanpy first: pip install -e '.[pbmc]'") from exc
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        data_file = out / "pbmc68k_reduced.h5ad"
        sc.datasets.pbmc68k_reduced().write_h5ad(data_file)
        report = train(data_file, out / "model_results", label="bulk_labels", input_scale="processed")
        print("Illustrative result only: PBMC dataset has no independent donor split.")
        print(json.dumps({"test_macro_f1": report["test_macro_f1"], "split": report["split_strategy"]}, indent=2))
    elif args.command == "train":
        report = train(args.input, args.out, args.label, args.group, args.input_scale,
                       args.n_genes, args.test_fraction, args.threshold, args.seed)
        print(json.dumps({"test_macro_f1": report["test_macro_f1"],
                          "test_balanced_accuracy": report["test_balanced_accuracy"],
                          "split_strategy": report["split_strategy"]}, indent=2))
    elif args.command == "benchmark":
        from .benchmark import benchmark
        result = benchmark(args.input, args.out, label=args.label, group=args.group,
                           input_scale=args.input_scale, n_genes=args.n_genes,
                           test_fraction=args.test_fraction, threshold=args.threshold,
                           folds=args.folds, seed=args.seed, models=args.models,
                           calibration=not args.no_calibration)
        print(json.dumps({"selected_model": result["selected_model"],
                          "selection_cv_macro_f1": result["selection_cv_macro_f1"],
                          "test_macro_f1": result["test_macro_f1"],
                          "test_accuracy": result["test_accuracy"],
                          "test_ece_10_bins": result["test_ece_10_bins"],
                          "split": result["split_strategy"],
                          "output": str(Path(args.out).resolve())}, indent=2))
    elif args.command == 'donor-eval':
        from .donor_eval import donor_eval
        if args.demo and args.input:
            raise SystemExit('Choose either --demo or --input, not both.')
        if not args.demo and not args.input:
            raise SystemExit('Use --input path/to/multidonor.csv or --demo.')
        input_path = (make_synthetic_demo(Path(args.out) / 'synthetic_six_donors.csv', seed=args.seed)
                      if args.demo else args.input)
        result = donor_eval(input_path, args.out, label=args.label, group=args.group,
                            input_scale=args.input_scale, n_genes=args.n_genes,
                            threshold=args.threshold, folds=args.folds, seed=args.seed,
                            models=args.models, calibration=not args.no_calibration)
        print(json.dumps({key: result[key] for key in ('n_donors', 'n_cells', 'pooled_known_accuracy',
                                                       'mean_donor_known_macro_f1',
                                                       'n_unseen_type_test_cells')}, indent=2))
        print(f'Reports: {Path(args.out).resolve()}')
    elif args.command == "qc":
        report = quality_control(args.input, args.out, label=args.label, group=args.group,
                                 layer=args.layer, mito_prefix=args.mito_prefix,
                                 min_genes=args.min_genes, max_genes=args.max_genes,
                                 min_counts=args.min_counts, max_mito_pct=args.max_mito_pct,
                                 min_cells_per_gene=args.min_cells_per_gene)
        print(json.dumps({"cells_before": report["cells_before"],
                          "cells_after": report["cells_after"],
                          "genes_after": report["genes_after"],
                          "filtered_counts": str(Path(args.out) / report["output_file"])}, indent=2))
    elif args.command == 'kang-prepare':
        from .kang import download_kang, prepare_kang_file
        source = download_kang(args.input) if args.download else args.input
        report = prepare_kang_file(source, args.out, condition=args.condition,
                                   max_per_donor=args.max_per_donor, seed=args.seed,
                                   min_genes=args.min_genes,
                                   max_mito_pct=args.max_mito_pct, layer=args.layer)
        print(json.dumps({k: report[k] for k in ('cells_after_qc', 'n_donors',
                                                 'n_cell_types', 'n_markers')}, indent=2))
        print(f'Prepared CSV: {Path(args.out).resolve() / "kang_prepared.csv"}')
    elif args.command == 'kang-audit':
        from .kang import audit_kang_results
        result = audit_kang_results(args.input, args.results, args.out)
        print(json.dumps(result, indent=2))
    elif args.command == 'condition-shift':
        from .condition_shift import evaluate_condition_shift, make_synthetic_shift
        if args.demo:
            source = make_synthetic_shift(Path(args.out) / 'synthetic_ctrl_stim.csv', seed=args.seed)
        else:
            source = args.input
        report = evaluate_condition_shift(source, args.out, label=args.label,
                                          group=args.group, condition=args.condition_col,
                                          n_genes=args.n_genes, threshold=args.threshold,
                                          folds=args.folds, seed=args.seed,
                                          models=args.models, calibration=not args.no_calibration)
        print(json.dumps({k: report[k] for k in ('n_donors', 'n_cells',
                   'ctrl_donor_mean_macro_f1', 'stim_donor_mean_macro_f1',
                   'mean_paired_delta_macro_f1_stim_minus_ctrl')}, indent=2))
        print(f'Reports: {Path(args.out).resolve()}')
    elif args.command == 'robustness':
        from .robustness import compare_strategies
        from .condition_shift import make_synthetic_shift
        if args.demo:
            source = make_synthetic_shift(Path(args.out) / 'synthetic_ctrl_stim.csv', seed=args.seed)
        else:
            source = args.input
        report = compare_strategies(source, args.out, label=args.label, group=args.group,
                                    condition=args.condition_col, n_genes=args.n_genes,
                                    threshold=args.threshold, folds=args.folds,
                                    seed=args.seed, models=args.models,
                                    calibration=not args.no_calibration)
        print(json.dumps({'n_donors': report['n_donors'], 'n_cells': report['n_cells'],
                          'demo_data': report['demo_data'],
                          'donor_mean_scores': report['donor_mean_scores']}, indent=2))
        print(f'Reports: {Path(args.out).resolve()}')
    elif args.command == 'ifn-audit':
        from .ifn_ablation import evaluate_ifn_ablation
        from .condition_shift import make_synthetic_shift
        source = (make_synthetic_shift(Path(args.out) / 'synthetic_ctrl_stim.csv', seed=args.seed)
                  if args.demo else args.input)
        report = evaluate_ifn_ablation(source, args.out, label=args.label, group=args.group,
                                       condition=args.condition_col, n_genes=args.n_genes,
                                       threshold=args.threshold, folds=args.folds,
                                       seed=args.seed, calibration=not args.no_calibration)
        print(json.dumps({'n_donors': report['n_donors'], 'n_cells': report['n_cells'],
                          'demo_data': report['demo_data'],
                          'mean_macro_f1_by_arm_condition': report['mean_macro_f1_by_arm_condition']},
                         indent=2))
        print(f'Reports: {Path(args.out).resolve()}')
    elif args.command == 'external-pbmc3k-prepare':
        from .external_validation import prepare_downloaded_pbmc3k
        report = prepare_downloaded_pbmc3k(args.out, args.raw_h5ad, args.labels_h5ad,
                                          min_genes=args.min_genes)
        print(json.dumps(report, indent=2, ensure_ascii=False))
    elif args.command == 'unknown-detect':
        from .unknown_detection import evaluate_unknown_types
        result = evaluate_unknown_types(args.train,args.external,args.out,
            n_genes=args.n_genes, folds=args.folds, seed=args.seed,
            train_condition=args.train_condition,
            known_retention=args.known_retention,
            min_feature_coverage=args.min_feature_coverage)
        print(json.dumps({'external_n_cells':result['external_n_cells'],
                          'external_known_cells':result['external_known_cells'],
                          'external_unknown_cells':result['external_unknown_cells'],
                          'best_params':result['best_params'],
                          'detectors':result['detectors']}, indent=2, ensure_ascii=False))
    elif args.command == 'open-set':
        from .open_set import evaluate_open_set
        r = evaluate_open_set(args.train,args.external,args.out,n_genes=args.n_genes,
                              folds=args.folds,seed=args.seed,neighbors=args.neighbors,
                              train_condition=args.train_condition,
                              known_retention=args.known_retention,
                              threshold_mode=args.threshold_mode,
                              min_feature_coverage=args.min_feature_coverage)
        print(json.dumps({'external_n_cells':r['external_n_cells'],
                          'external_unknown_cells':r['external_unknown_cells'],
                          'best_params':r['best_params'],
                          'detectors':{k:{'known_retention':v['known_retention'],
                                          'unknown_rejection_recall':v['unknown_rejection_recall'],
                                          'unknown_auroc':v['unknown_auroc']}
                                      for k,v in r['detectors'].items()}},
                         indent=2,ensure_ascii=False))
    elif args.command == 'external-validate':
        from .external_validation import validate_external
        report = validate_external(args.train, args.external, args.out,
                                   n_genes=args.n_genes, folds=args.folds, seed=args.seed,
                                   train_condition=args.train_condition,
                                   threshold=args.threshold,
                                   min_feature_coverage=args.min_feature_coverage)
        print(json.dumps(report, indent=2, ensure_ascii=False))
    elif args.command == "predict":
        frame = predict(args.input, args.model, args.out, args.threshold)
        print(f"Saved {len(frame)} predictions to {args.out}")


if __name__ == "__main__":
    main()
