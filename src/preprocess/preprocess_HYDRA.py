"""Build charge curves and reference-test SOH labels from the HYDRA release."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

NOMINAL_AH = 3.5
COLUMNS = ['dev_uid', 'unit_id', 'chl_id', 'test_id', 'Cycle [#]', 'step_id',
           'StepTime [s]', 'Current [A]', 'Voltage [V]', 'Capacity [Ah]']


def steps(value) -> list[int]:
    if pd.isna(value):
        return []
    text = str(value).replace('03-Jun', '3-6').replace('08-Nov', '8-11')
    return [int(part.split('-')[0].strip()) for part in text.split(',')]


def metadata(path: Path) -> dict:
    frame = pd.read_csv(path)
    mapping = {}
    for _, row in frame.iterrows():
        key = tuple(int(row[name]) for name in ('Device ID', 'Unit ID', 'Channel ID', 'Test ID'))
        mapping[key] = {
            'cell_id': row['Cell'],
            'reference': steps(row['soh_step_id']),
            'cycling': steps(row['cyc_step_id']),
        }
    return mapping


def capacity_ah(time: np.ndarray, current: np.ndarray) -> float:
    delta = np.diff(time)
    valid = np.isfinite(delta) & (delta > 0) & (delta <= 3600)
    return float(np.sum(-current[1:][valid] * delta[valid]) / 3600)


def charge_curve(voltage: np.ndarray, current: np.ndarray,
                 capacity: np.ndarray) -> dict | None:
    valid = (np.isfinite(voltage) & np.isfinite(current) & np.isfinite(capacity)
             & (current > 0.035))
    if valid.sum() < 10 or np.max(voltage[valid]) < 3.7:
        return None
    v, i, q = voltage[valid], current[valid], capacity[valid]
    if np.max(q) - np.min(q) < 0.05:
        return None
    source, target = np.linspace(0, 1, len(v)), np.linspace(0, 1, 400)
    return {
        'voltage_in_V': np.interp(target, source, v).astype(np.float32),
        'current_in_A': np.interp(target, source, i).astype(np.float32),
        'charge_capacity_in_Ah': np.interp(target, source, q).astype(np.float32),
    }


def stats_from_record(record: dict) -> dict:
    capacities = record['reference_capacity_ah']
    return {
        'cell_id': record['cell_id'],
        'n_cycles': len(record['cycle_data']),
        'n_capacity_tests': len(capacities),
        'first_capacity_ah': float(capacities[0]),
        'last_capacity_ah': float(capacities[-1]),
        'reference_discharge_current_a': record['reference_discharge_current_a'],
        'reference_cycle_indices': record['reference_cycle_indices'],
        'first_observed_below_80_cycle': record['eol_cycle'],
    }


def convert(path: Path, mapping: dict, output_dir: Path, resume: bool = False) -> dict:
    parquet = pq.ParquetFile(path)
    if resume:
        first = next(parquet.iter_batches(batch_size=1, columns=COLUMNS[:4]))
        device_key = tuple(int(first.column(i)[0].as_py()) for i in range(4))
        existing = output_dir / f"{mapping[device_key]['cell_id']}.pkl"
        if (existing.exists() and existing.stat().st_mtime >= max(
                path.stat().st_mtime, Path(__file__).stat().st_mtime)):
            with existing.open('rb') as stream:
                return stats_from_record(pickle.load(stream))
    curves, references = [], []
    pending = {}
    cell_id = None
    carry_key, carry_parts = None, []

    def finish() -> None:
        nonlocal cell_id
        if carry_key is None:
            return
        device_key = carry_key[:4]
        if device_key not in mapping:
            raise ValueError(f'No metadata for {path.name}: {device_key}')
        spec = mapping[device_key]
        if cell_id is None:
            cell_id = spec['cell_id']
        elif cell_id != spec['cell_id']:
            raise ValueError(f'Multiple cells in {path.name}')
        cycle, step = carry_key[4:]
        time, current, voltage, capacity = (
            np.concatenate([part[j] for part in carry_parts]) for j in range(4)
        )
        charge_steps = set(spec['cycling']) | {start - 2 for start in spec['reference']}
        if step in charge_steps:
            curve = charge_curve(voltage, current, capacity)
            if curve is not None:
                curves.append(curve)
                if step + 2 in spec['reference']:
                    pending[(device_key, cycle, step + 2)] = len(curves) - 1
        if step in spec['reference'] and (device_key, cycle, step) in pending:
            finite = np.isfinite(time) & np.isfinite(current) & np.isfinite(voltage)
            t, i, v = time[finite], current[finite], voltage[finite]
            if (len(t) >= 20 and np.max(i) < -0.04
                    and v[0] > 4.0 and v[-1] <= 2.52):
                measured = capacity_ah(t, i)
                if 1.5 <= measured <= 4.0:
                    references.append((pending[(device_key, cycle, step)], measured,
                                       round(float(np.median(-i)), 1)))

    for batch in parquet.iter_batches(batch_size=200_000, columns=COLUMNS):
        frame = batch.to_pandas()
        keys = [frame[name].to_numpy() for name in COLUMNS[:6]]
        n = len(frame)
        boundaries = np.flatnonzero(np.logical_or.reduce(
            [column[1:] != column[:-1] for column in keys]
        )) + 1
        cuts = np.r_[0, boundaries, n]
        arrays = [frame[name].to_numpy(dtype=np.float64, na_value=np.nan)
                  for name in COLUMNS[6:]]
        for start, end in zip(cuts[:-1], cuts[1:]):
            key = tuple(int(column[start]) for column in keys)
            if key != carry_key:
                finish()
                carry_key, carry_parts = key, []
            carry_parts.append(tuple(column[start:end].copy() for column in arrays))
    finish()
    if cell_id is None:
        raise ValueError(f'No cell data in {path}')
    if not references:
        return {'cell_id': cell_id, 'n_cycles': len(curves), 'n_capacity_tests': 0}
    rates = Counter(rate for _, _, rate in references)
    dominant_rate = max(rates, key=lambda rate: (rates[rate], -rate))
    references = sorted({(index, value) for index, value, rate in references
                         if rate == dominant_rate})
    first, last = references[0][0], references[-1][0]
    curves = curves[first:last + 1]
    reference_indices = np.array([index - first for index, _ in references])
    reference_capacity = np.array([value for _, value in references])
    soh = np.interp(np.arange(len(curves)), reference_indices,
                    reference_capacity / NOMINAL_AH)
    below = np.flatnonzero(reference_capacity / NOMINAL_AH < 0.8)
    eol_cycle = int(reference_indices[below[0]] + 1) if len(below) else None
    record = {
        'cell_id': cell_id,
        'nominal_capacity_in_Ah': NOMINAL_AH,
        'cathode_material': 'unknown',
        'cycle_data': curves,
        'full_soh_series': soh.astype(np.float32),
        'eol_cycle': eol_cycle,
        'reference_cycle_indices': reference_indices.tolist(),
        'reference_capacity_ah': reference_capacity.tolist(),
        'reference_discharge_current_a': dominant_rate,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f'{cell_id}.pkl').open('wb') as stream:
        pickle.dump(record, stream, protocol=pickle.HIGHEST_PROTOCOL)
    return stats_from_record(record)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw-dir', type=Path, default=Path('data/raw/hydra'))
    parser.add_argument('--output-dir', type=Path, default=Path('data/preprocessed/HYDRA'))
    parser.add_argument('--paths', nargs='*', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    paths = args.paths or sorted(args.raw_dir.glob('INR18650_MJ1_*.parquet'))
    if not args.paths and len(paths) != 32:
        raise ValueError(f'Expected 32 HYDRA Parquet files, found {len(paths)}')
    mapping = metadata(args.raw_dir / 'metadata.csv')
    stats = []
    for path in paths:
        result = convert(path, mapping, args.output_dir, resume=args.resume)
        stats.append(result)
        print(path.name, result['cell_id'], result['n_cycles'],
              result['n_capacity_tests'], result.get('first_observed_below_80_cycle'), flush=True)
    if not args.paths:
        (args.output_dir / 'manifest.json').write_text(json.dumps({
            'source': 'https://doi.org/10.5281/zenodo.13318553',
            'capacity_method': 'amp-hour integration of the complete SOH check-up discharge at the dominant per-cell test current',
            'soh_method': 'reference capacity divided by 3.5 Ah; linear interpolation between tests',
            'eol_method': 'first measured check-up below 80% SOH',
            'cells': stats,
        }, indent=2) + '\n')


if __name__ == '__main__':
    main()
