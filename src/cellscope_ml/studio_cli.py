"""Scriptable training/prediction using the same portable model as Streamlit UI."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
from .studio import fit_portable, model_from_json, model_to_json, read_uploaded, predict_portable, report_predictions, results_zip


def main(argv=None):
    parser = argparse.ArgumentParser(description='CellScope Studio v1.0 (portable JSON models)')
    sub = parser.add_subparsers(dest='cmd', required=True)
    tr = sub.add_parser('train', help='Train / validate model')
    tr.add_argument('--input', required=True)
    tr.add_argument('--out', default='studio_training')
    tr.add_argument('--label', default='cell_type')
    tr.add_argument('--group', default='donor')
    tr.add_argument('--genes', type=int, default=50)
    tr.add_argument('--mode', choices=['processed','counts'], default='processed')
    tr.add_argument('--full-transcriptome', action='store_true')
    pr = sub.add_parser('predict', help='Infer on new cells')
    pr.add_argument('--model', required=True)
    pr.add_argument('--input', required=True)
    pr.add_argument('--out', default='studio_predictions')
    pr.add_argument('--mode', choices=['processed','counts'], default='processed')
    pr.add_argument('--full-transcriptome', action='store_true')
    pr.add_argument('--threshold', type=float, default=0.65)
    args = parser.parse_args(argv)
    try:
        if args.cmd == 'train':
            input_path = Path(args.input)
            data = read_uploaded(input_path.read_bytes(), input_path.name, mode=args.mode,
                                 full_transcriptome=args.full_transcriptome)
            model, report, holdout = fit_portable(data, label=args.label, group=args.group or None,
                                                   n_genes=args.genes)
            out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
            (out/'model.cellscope.json').write_bytes(model_to_json(model))
            (out/'validation.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
            holdout.to_csv(out/'holdout_predictions.csv', index=False)
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            model = model_from_json(Path(args.model).read_bytes())
            input_path = Path(args.input)
            data = read_uploaded(input_path.read_bytes(), input_path.name, mode=args.mode,
                                 required_genes=model['selected_genes'], full_transcriptome=args.full_transcriptome)
            pred = predict_portable(model, data, threshold=args.threshold)
            ref = data.metadata['cell_type'].astype(str).tolist() if 'cell_type' in data.metadata and data.metadata.cell_type.notna().all() else None
            summary = report_predictions(pred, known_labels=model['classes'], reference=ref)
            out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
            pred.to_csv(out/'predictions.csv', index=False)
            (out/'results.zip').write_bytes(results_zip(pred, summary, model))
            print(json.dumps(summary, ensure_ascii=False, indent=2))
    except (OSError, ValueError, ImportError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
