"""Evaluate pretrained Four-Level checkpoints on held-out scenario datasets."""

from __future__ import annotations

import argparse
import bisect
import fnmatch
import gc
import json
import os
import random
import sys
import zipfile
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from scripts.evaluate import _eval_dl, _load_model
from src.config import load_config
from src.data.cycle_dataset import RULDataset, SOHPointDataset, SOHTrajDataset
from src.models.registry import ALL_MODELS, get_spec
from src.utils import (build_charge_curve_tensor, compute_eol, compute_soh_series,
                       get_charge_curve, load_pkl, scan_pkl_dir)

DATASET = 'cmu_evtol'
RAW = ROOT / 'data/preprocessed/CMU_EVTOL'
RESULTS = ROOT / 'results/external/cmu_evtol'
DATASETS = {'soh_point': SOHPointDataset, 'soh_traj': SOHTrajDataset, 'rul': RULDataset}


def batlinet_reference(task: str, cfg: dict, n_ref: int = 64):
    """Select the original training references without resampling every training curve."""
    data = cfg['data']
    early = data['early_cycle']
    threshold = data['eol_threshold']
    files = [path for directory in data['train_dirs'] for path in scan_pkl_dir(directory)
             if not any(fnmatch.fnmatch(path.name, pattern)
                        for pattern in data['exclude_pattern'])]
    batteries = []
    channels = 2 if task == 'soh_point' else 3
    group = 'soh_point' if task == 'soh_point' else 'history'
    for path in files:
        cache = ROOT / 'data/cache' / group / path.parent.name / f'{path.stem}.npz'
        if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
            with zipfile.ZipFile(cache) as archive:
                with archive.open('curves.npy') as array:
                    version = np.lib.format.read_magic(array)
                    reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                              else np.lib.format.read_array_header_2_0)
                    shape = reader(array)[0]
            if shape[1:] != (channels, data['curve_length']):
                raise ValueError(f'Unexpected cache input shape: {cache}: {shape}')
            with np.load(cache, allow_pickle=True) as metadata:
                valid = int(metadata['valid_cycles'])
                eol = metadata['eol'].item()
                material = str(metadata['cathode_material'].item())
        else:
            try:
                cell = load_pkl(str(path))
                soh = compute_soh_series(cell)
            except (OSError, KeyError, ValueError):
                continue
            nominal = cell.get('nominal_capacity_in_Ah') or 1.0
            valid = 0
            for cycle in cell['cycle_data'][:len(soh) if task == 'soh_point' else early]:
                voltage = np.asarray(cycle.get('voltage_in_V', []))
                current = np.asarray(cycle.get('current_in_A', []))
                charge = np.asarray(cycle.get('charge_capacity_in_Ah', []))
                size = min(len(voltage), len(current), len(charge))
                if size < 5 or np.count_nonzero(
                    (current[:size] > 0.01 * nominal)
                    & np.isfinite(voltage[:size]) & np.isfinite(current[:size])
                    & np.isfinite(charge[:size])
                ) < 5:
                    break
                valid += 1
            eol = cell.get('eol_cycle')
            if eol is None:
                eol = compute_eol(soh, threshold=threshold, fallback_total=False)
            material = str(cell.get('cathode_material', 'unknown'))
        if not valid or task == 'rul' and (eol is None or eol <= early):
            continue
        upper = valid if task == 'soh_point' else min(early, valid, valid if eol is None else eol - 1)
        batteries.append((path, upper, material))
    print(f'BatLiNet reference index: {len(batteries)} cells', flush=True)

    groups = {}
    for index, (_, _, material) in enumerate(batteries):
        groups.setdefault(material, []).append(index)
    rng = random.Random(data['split_seed'])
    train_indices = []
    for material in sorted(groups):
        group = groups[material]
        rng.shuffle(group)
        n_val = max(1, round(len(group) * data['val_ratio'])) if len(group) > 1 else 0
        train_indices.extend(group[n_val:])
    starts = [0]
    for index in train_indices:
        starts.append(starts[-1] + max(0, batteries[index][1] - data['seq_len'] + 1))
    chosen = np.random.default_rng(42).choice(starts[-1], min(n_ref, starts[-1]), replace=False)
    samples = []
    for position in chosen:
        train_position = bisect.bisect_right(starts, int(position)) - 1
        path = batteries[train_indices[train_position]][0]
        useable = data['seq_len'] + int(position) - starts[train_position]
        cell = load_pkl(str(path))
        soh = compute_soh_series(cell).astype(np.float32)
        nominal = cell.get('nominal_capacity_in_Ah') or 1.0
        if task == 'soh_point':
            curve = get_charge_curve(cell['cycle_data'][useable - 1], nominal,
                                     data['curve_length'], include_capacity=False)
            curves = curve[None]
            mask = np.ones(1, dtype=np.float32)
            label = np.array([np.clip(soh[useable - 1], 0.0, 1.0)], dtype=np.float32)
        else:
            curves, _ = build_charge_curve_tensor(cell, early, data['curve_length'],
                                                   include_capacity=True)
            curves[useable:] = 0.0
            mask = np.zeros(early, dtype=np.float32)
            mask[:useable] = 1.0
            if task == 'rul':
                eol = cell.get('eol_cycle')
                if eol is None:
                    eol = compute_eol(soh, threshold=threshold, fallback_total=False)
                label = np.array([float(eol)], dtype=np.float32)
            else:
                label = np.zeros(5000, dtype=np.float32)
                length = min(len(soh), len(label))
                label[:length] = (soh[:length] - threshold) / (1.0 - threshold)
        samples.append((torch.from_numpy(curves), torch.from_numpy(label),
                        torch.from_numpy(mask)))
    return tuple(torch.stack([sample[index] for sample in samples]) for index in range(3))


def dataset_for_task(task: str, cfg: dict):
    data = cfg['data']
    manifest = json.loads((RAW / 'manifest.json').read_text())
    eligible = {item['cell_id'] for item in manifest['cells']
                if item['n_capacity_tests'] >= (2 if task == 'soh_traj' else 1)}
    files = [str(path) for path in sorted(RAW.glob('*.pkl')) if path.stem in eligible]
    dataset = DATASETS[task](
        str(RAW), pkl_files=files, soh_threshold=data['soh_threshold'],
        eol_threshold=data['eol_threshold'], early_cycle=data['early_cycle'],
        seq_len=data['seq_len'], curve_length=data['curve_length'],
    )
    if task == 'soh_point':
        reference = {item['cell_id']: set(item['reference_cycle_indices'])
                     for item in manifest['cells']}
        dataset._samples = [
            (index, cycle) for index, cycle in dataset._samples
            if cycle - 1 in reference[dataset._batteries[index]['cell_id']]
        ]
    if not len(dataset):
        raise ValueError(f'No valid external samples for {task}')
    return dataset


def write_summary(model_dir: Path, task: str, model: str, seeds: list[int]) -> None:
    records = {}
    for seed in seeds:
        path = model_dir / f'seed{seed}' / 'results.json'
        if path.exists():
            records[str(seed)] = json.loads(path.read_text())
    keys = ('rmse', 'mae', 'mape')
    statistics = {kind: {key: float(function([item[key] for item in records.values()]))
                          for key in keys}
                  for kind, function in [('mean', np.mean), ('std', np.std)]}
    (model_dir / 'summary.json').write_text(json.dumps({
        'external_dataset': DATASET, 'source_domain': 'four_level',
        'task': task, 'model': model, 'n_seeds': len(records),
        'seeds': records, 'statistics': statistics,
    }, indent=2) + '\n')


def complete_result(path: Path, checkpoint: Path, n_samples: int) -> bool:
    if not path.exists():
        return False
    result = json.loads(path.read_text())
    return (result.get('external_dataset') == DATASET
            and result.get('source_domain') == 'four_level'
            and result.get('checkpoint') == str(checkpoint.relative_to(ROOT))
            and result.get('n_samples') == n_samples)


def main() -> None:
    global DATASET, RAW, RESULTS
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=('cmu_evtol', 'hydra'), default='cmu_evtol')
    parser.add_argument('--task', required=True, choices=sorted(DATASETS))
    parser.add_argument('--models', nargs='*')
    parser.add_argument('--seeds', nargs='*', type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--exclude-batlinet', action='store_true')
    args = parser.parse_args()
    DATASET = args.dataset
    RAW = ROOT / ('data/preprocessed/CMU_EVTOL' if DATASET == 'cmu_evtol' else 'data/preprocessed/HYDRA')
    RESULTS = ROOT / 'results/external' / DATASET
    torch.set_num_threads(2)
    models = args.models or sorted(ALL_MODELS[args.task] - {'batlinet'}) + ['batlinet']
    if args.exclude_batlinet:
        models = [model for model in models if model != 'batlinet']
    if not set(models) <= ALL_MODELS[args.task]:
        raise ValueError(f'Unknown models: {set(models) - ALL_MODELS[args.task]}')
    cfg = load_config('configs/default.yaml', 'configs/domains/four_level.yaml')
    cfg['data']['task'] = args.task
    dataset = dataset_for_task(args.task, cfg)
    print(f'{args.task}: {len(dataset)} samples from {dataset.n_batteries} cells', flush=True)
    device = f'cuda:{args.gpu}' if args.gpu is not None and torch.cuda.is_available() else 'cpu'
    reference = None
    for model_name in models:
        spec = get_spec(model_name, args.task)
        model_dir = RESULTS / args.task / model_name
        def checkpoint_for(seed: int) -> Path:
            extension = 'best.pkl' if spec.build_fn is None else 'best.pt'
            return ROOT / 'results/four_level' / args.task / model_name / f'seed{seed}' / extension
        if all(complete_result(model_dir / f'seed{seed}' / 'results.json',
                               checkpoint_for(seed), len(dataset)) for seed in args.seeds):
            write_summary(model_dir, args.task, model_name, args.seeds)
            continue
        if model_name == 'batlinet' and reference is None:
            reference = batlinet_reference(args.task, cfg)
        batch_size = cfg['train'].get('soh_point_batch_size' if args.task == 'soh_point'
                                      else 'batch_size', 32)
        if spec.batch_size_cap:
            batch_size = min(batch_size, spec.batch_size_cap)
        for seed in args.seeds:
            checkpoint = checkpoint_for(seed)
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            target = model_dir / f'seed{seed}'
            target.mkdir(parents=True, exist_ok=True)
            if complete_result(target / 'results.json', checkpoint, len(dataset)):
                continue
            if spec.build_fn is None:
                evaluate = import_module(f'src.train.{args.task}.train_severson').evaluate
                metrics = evaluate(dataset, str(checkpoint), output_dir=target / 'test')
            else:
                model = _load_model(spec, cfg, str(checkpoint), device)
                if reference is not None and model_name == 'batlinet':
                    model.set_reference(*(tensor.to(device) for tensor in reference))
                metrics = _eval_dl(cfg, args.task, model, dataset, batch_size,
                                   device, str(checkpoint), str(target / 'test'))
                del model
                gc.collect()
                if device.startswith('cuda'):
                    torch.cuda.empty_cache()
            result = {
                'external_dataset': DATASET, 'source_domain': 'four_level',
                'checkpoint': str(checkpoint.relative_to(ROOT)),
                'task': args.task, 'model': model_name, 'seed': seed,
                'n_samples': len(dataset), 'n_batteries': dataset.n_batteries,
                'soh_labels': ('measured capacity tests' if args.task == 'soh_point'
                               else 'first measured capacity test below 80% SOH' if args.task == 'rul'
                               else 'interpolated between measured capacity tests'),
                **metrics,
            }
            (target / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
            print(f'{args.task} {model_name} seed{seed}: {metrics}', flush=True)
        write_summary(model_dir, args.task, model_name, args.seeds)


if __name__ == '__main__':
    main()
