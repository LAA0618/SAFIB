"""Standalone stabilized SAFIB training entry point."""
import argparse
from datetime import datetime
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import time

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / 'src'


def parse_missing_ratio(value):
    try:
        ratio = float(Fraction(str(value)))
    except (ValueError, ZeroDivisionError):
        raise argparse.ArgumentTypeError('Use a float or fraction, such as 0.666 or 2/3.')
    if not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise argparse.ArgumentTypeError('missing_ratio must lie in [0, 1].')
    return ratio


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def check_data(data_root, dataset, missing_modal, missing_ratio, missing_file):
    import numpy as np
    import pandas as pd
    folder = data_root / dataset
    required = [folder / f'{dataset}.inter', folder / 'image_feat.npy', folder / 'text_feat.npy']
    mask = None
    if missing_modal:
        ratio_name = f'{missing_ratio:.3f}'.rstrip('0').rstrip('.')
        mask = Path(missing_file) if missing_file else folder / f'missing_items_{ratio_name}.npy'
        if not mask.is_absolute():
            mask = folder / mask
        mask = mask.resolve()
        required.append(mask)
    for path in required:
        if not path.is_file():
            raise FileNotFoundError('Required input is missing: ' + str(path))
    frame = pd.read_csv(required[0], sep='\t', usecols=['userID', 'itemID', 'x_label'])
    n_items = int(frame.itemID.max()) + 1
    if set(frame.x_label.unique()) != {0, 1, 2}:
        raise ValueError('Expected existing train/validation/test labels 0, 1, 2.')
    feature_shapes = {}
    for name in ['image_feat.npy', 'text_feat.npy']:
        array = np.load(folder / name, mmap_mode='r', allow_pickle=False)
        if array.ndim != 2 or array.shape[0] != n_items:
            raise ValueError('Feature row count does not match interaction item IDs: ' + name)
        feature_shapes[name] = list(array.shape)
    report = {'dataset': dataset, 'n_users': int(frame.userID.max()) + 1,
              'n_items': n_items, 'interactions': len(frame), 'feature_shapes': feature_shapes}
    if mask:
        groups = np.load(mask, allow_pickle=True).item()
        for name in ['t', 'v', 'all']:
            ids = np.asarray(groups[name])
            if not np.issubdtype(ids.dtype, np.integer) or np.any((ids < 0) | (ids >= n_items)):
                raise ValueError('Invalid item IDs in mask group: ' + name)
        report['mask_sha256'] = hashlib.sha256(mask.read_bytes()).hexdigest()
        report['image_missing'] = int(np.union1d(groups['v'], groups['all']).size)
        report['text_missing'] = int(np.union1d(groups['t'], groups['all']).size)
    return report, str(mask) if mask else ''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', '-m', choices=['SAFIB'], default='SAFIB')
    parser.add_argument('--dataset', '-d', choices=['baby', 'sports', 'clothing'], default='baby')
    parser.add_argument('--gpu_id', '-g', default='0')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--cpu_threads', type=int, default=4)
    parser.add_argument('--missing_modal', type=int, choices=[0, 1], default=1)
    parser.add_argument('--missing_ratio', type=parse_missing_ratio, default=0.666)
    parser.add_argument('--missing_items_file', default='')
    parser.add_argument('--data_root', type=Path, default=REPOSITORY_ROOT / 'data')
    parser.add_argument('--user_cold_start', '--cold_start_users', dest='cold_start_users', type=int, choices=[0, 1], default=0)
    parser.add_argument('--cold_start_max_interactions', type=int, default=5)
    parser.add_argument('--seed', type=int, default=999)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--stopping_step', type=int, default=20)
    parser.add_argument('--train_batch_size', type=int, default=2048)
    parser.add_argument('--eval_batch_size', type=int, default=4096)
    parser.add_argument('--output_dir', type=Path)
    parser.add_argument('--check_data', action='store_true', help='Validate local inputs and exit without training.')
    parser.add_argument('--verification_only', action='store_true', help='Mark a short integration test as non-paper output.')
    args = parser.parse_args()
    if min(args.epochs, args.stopping_step, args.train_batch_size, args.eval_batch_size, args.cpu_threads) < 1:
        parser.error('Epoch, patience, batch and thread counts must be positive.')
    data_root = args.data_root.resolve()
    data_report, mask = check_data(data_root, args.dataset, args.missing_modal, args.missing_ratio, args.missing_items_file)
    if args.check_data:
        print(json.dumps(data_report, ensure_ascii=False, indent=2))
        return
    output = (args.output_dir or REPOSITORY_ROOT / 'runs' /
              f'{args.dataset}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}').resolve()
    if output.exists():
        raise FileExistsError('Refusing to overwrite an existing run: ' + str(output))
    os.environ['CUDA_VISIBLE_DEVICES'] = '' if args.cpu else str(args.gpu_id)
    os.environ['NUMEXPR_MAX_THREADS'] = '48'
    os.environ['MMREC_LOG_DIR'] = str(output / 'log')
    os.chdir(SOURCE_ROOT)
    import torch
    from utils.quick_start import quick_start
    if not args.cpu and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; select --cpu explicitly to use the CPU.')
    torch.set_num_threads(args.cpu_threads)
    config_dict = {
        'gpu_id': args.gpu_id, 'use_gpu': not args.cpu,
        'data_path': str(data_root) + os.sep, 'missing_items_file': mask,
        'missing_modal': args.missing_modal, 'missing_ratio': args.missing_ratio,
        'cold_start_users': bool(args.cold_start_users),
        'cold_start_max_interactions': args.cold_start_max_interactions,
        'seed': [args.seed], 'hyper_parameters': [], 'epochs': args.epochs,
        'stopping_step': args.stopping_step, 'train_batch_size': args.train_batch_size,
        'eval_batch_size': args.eval_batch_size, 'metrics': ['Recall', 'NDCG', 'Precision', 'MAP'],
        'topk': [5, 10, 20, 50], 'valid_metric': 'Recall@20',
        'checkpoint_dir': str(output / 'saved'), 'recommend_topk': str(output / 'recommend_topk'),
        'numerical_diagnostics_file': str(output / 'numerical_diagnostics.json'),
        'numerical_policy': 'band_projector_hybrid_v2',
    }
    output.mkdir(parents=True)
    write_json(output / 'run_config.json', {'config_overrides': config_dict, 'data': data_report,
                                          'verification_only': args.verification_only,
                                          'pytorch': torch.__version__, 'cuda': torch.version.cuda,
                                          'cpu_threads': args.cpu_threads})
    write_json(output / 'status.json', {'status': 'running', 'pid': os.getpid(), 'verification_only': args.verification_only})
    print('Output directory: ' + str(output), flush=True)
    started = time.perf_counter()
    try:
        results = quick_start(model='SAFIB', dataset=args.dataset, config_dict=config_dict, save_model=False)
        if len(results) != 1:
            raise RuntimeError('Expected one seed and one fixed configuration.')
        _, validation, test = results[0]
        write_json(output / 'result.json', {'dataset': args.dataset, 'seed': args.seed,
                                          'best_validation': validation, 'test_at_best_validation': test,
                                          'numerical_policy': 'band_projector_hybrid_v2',
                                          'verification_only': args.verification_only})
        write_json(output / 'status.json', {'status': 'completed', 'elapsed_seconds': time.perf_counter() - started,
                                          'verification_only': args.verification_only})
    except BaseException as exc:
        write_json(output / 'status.json', {'status': 'failed', 'error': repr(exc),
                                          'elapsed_seconds': time.perf_counter() - started,
                                          'verification_only': args.verification_only})
        raise


if __name__ == '__main__':
    main()
