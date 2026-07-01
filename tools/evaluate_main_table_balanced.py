# Copyright (c) OpenMMLab. All rights reserved.
"""Main-table evaluation with MOFGCN-style balanced pairs.

This is the formal reporting entry point for the comparable main table.  It
uses all observed positives, samples the same number of observed negatives, and
selects the threshold by macro-F1 sweep by default.  Only the four main table
metrics are printed and written to ``main_table.csv``.
"""

import argparse
from pathlib import Path

import mmcv
import pandas as pd
import torch
from mmcv import DictAction

from evaluate_mofgcn_balanced import (attach_predictions, build_eval_dataset,
                                      build_loaded_model, build_loader,
                                      collect_prediction_frame,
                                      configure_seed_and_fold,
                                      make_balanced_subset, metrics_for_frame,
                                      resolve_device, select_threshold,
                                      safe_to_csv)
from mmcls.utils import setup_multi_processes


def parse_args():
    parser = argparse.ArgumentParser(
        description='Write MOFGCN-style balanced main-table metrics.')
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--split', default='val')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--dataset-name', default=None)
    parser.add_argument('--model-name', default='Ours')
    parser.add_argument('--response-file', default=None)
    parser.add_argument('--train-response-file', default=None)
    parser.add_argument('--null-mask-file', default=None)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--repeat', type=int, default=0)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--num-folds', type=int, default=5)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument(
        '--threshold-policy',
        choices=['fixed', 'macro_f1_sweep'],
        default='macro_f1_sweep')
    parser.add_argument('--threshold-start', type=float, default=0.1)
    parser.add_argument('--threshold-end', type=float, default=0.9)
    parser.add_argument('--threshold-step', type=float, default=0.05)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--workers-per-gpu', type=int, default=None)
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='Override config options, e.g. data.val_samples_per_gpu=512.')
    args = parser.parse_args()
    args.use_all_positives = True
    return args


def infer_dataset_name(config):
    text = Path(config).name.lower()
    if 'ccle' in text:
        return 'CCLE'
    if 'gdsc' in text:
        return 'GDSC'
    return 'Dataset'


def write_main_table_txt(main_table, path, overwrite):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f'{path} already exists. Use --overwrite or a new --out-dir.')
    with path.open('w', encoding='utf-8') as f:
        f.write(main_table.to_string(index=False))
        f.write('\n')


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = mmcv.Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    configure_seed_and_fold(cfg, args)
    setup_multi_processes(cfg)
    cfg.model.pretrained = None

    device = resolve_device(args.device)
    dataset = build_eval_dataset(cfg, args)
    model = build_loaded_model(cfg, args.checkpoint, dataset, device)
    loader = build_loader(cfg, dataset, args)
    prediction_frame = collect_prediction_frame(model, loader, dataset)

    balanced_frame, balanced_audit = make_balanced_subset(
        prediction_frame, dataset, args)
    threshold = select_threshold(
        balanced_frame['y_true'].values,
        balanced_frame['score_sensitive'].values,
        args)
    balanced_metrics = metrics_for_frame(
        balanced_frame, 'mofgcn_style_balanced_eval', threshold)
    balanced_metrics['threshold_policy'] = args.threshold_policy

    imbalanced_threshold = select_threshold(
        prediction_frame['y_true'].values,
        prediction_frame['score_sensitive'].values,
        args)
    imbalanced_metrics = metrics_for_frame(
        prediction_frame, 'imbalanced_pair_eval', imbalanced_threshold)
    imbalanced_metrics['threshold_policy'] = args.threshold_policy

    dataset_name = args.dataset_name or infer_dataset_name(args.config)
    main_table = pd.DataFrame([{
        'Dataset': dataset_name,
        'Model': args.model_name,
        'AUC': balanced_metrics['auc'],
        'ACC': balanced_metrics['acc'],
        'Precision': balanced_metrics['precision'],
        'F1': balanced_metrics['f1'],
    }])

    diagnostics = pd.DataFrame([imbalanced_metrics, balanced_metrics])
    for key, value in balanced_audit.items():
        diagnostics.loc[
            diagnostics['eval_name'].eq('mofgcn_style_balanced_eval'),
            key] = value

    safe_to_csv(main_table, out_dir / 'main_table.csv', args.overwrite)
    write_main_table_txt(
        main_table, out_dir / 'main_table.txt', args.overwrite)
    safe_to_csv(
        attach_predictions(balanced_frame, threshold),
        out_dir / 'predictions_balanced.csv',
        args.overwrite)
    safe_to_csv(
        diagnostics,
        out_dir / 'diagnostics_optional.csv',
        args.overwrite)

    print(main_table.to_string(index=False))
    print(f'Wrote balanced main-table evaluation to: {out_dir}')


if __name__ == '__main__':
    main()
