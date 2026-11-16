"""Convert CMU eVTOL cell logs into charge curves and capacity-test labels."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


NOMINAL_AH = 3.0
COLUMNS = ['time_s', 'Ecell_V', 'I_mA', 'QCharge_mA_h', 'Ns']


def integrate_ah(time_s: np.ndarray, current_a: np.ndarray, mask: np.ndarray) -> float:
    """Right-rectangle amp-hour integration, excluding recording gaps over one hour."""
    delta = np.diff(time_s, prepend=time_s[0])
    valid = mask & np.isfinite(delta) & (delta > 0) & (delta <= 3600)
    return float(np.sum(np.abs(current_a[valid]) * delta[valid]) / 3600)


def extract_cycles(frame: pd.DataFrame) -> list[dict]:
    time = frame['time_s'].to_numpy(dtype=np.float64)
    voltage = frame['Ecell_V'].to_numpy(dtype=np.float64)
    current = frame['I_mA'].to_numpy(dtype=np.float64) / 1000
    charged_ah = frame['QCharge_mA_h'].to_numpy(dtype=np.float64) / 1000
    segment = frame['Ns'].to_numpy(dtype=np.int64)
    starts = np.r_[0, np.flatnonzero((segment[1:] < segment[:-1]) & (current[1:] > 0.03)) + 1]
    ends = np.r_[starts[1:], len(frame)]
    cycles = []
    for start, end in zip(starts, ends):
        t, v, i = time[start:end], voltage[start:end], current[start:end]
        q = charged_ah[start:end]
        charge = (i > 0.03) & np.isfinite(v) & np.isfinite(t) & np.isfinite(q)
        discharge = (i < -0.05) & np.isfinite(v) & np.isfinite(t)
        if charge.sum() < 5 or integrate_ah(t, i, charge) < 0.5:
            continue
        q_discharge = integrate_ah(t, i, discharge)
        is_capacity_test = (
            discharge.sum() >= 30
            and q_discharge >= 0.5
            and np.max(-i[discharge]) < 1.2
            and np.min(v[discharge]) <= 2.52
        ) if discharge.any() else False
        charge_i, charge_v, charge_q = i[charge], v[charge], q[charge]
        source = np.linspace(0, 1, len(charge_i))
        target = np.linspace(0, 1, 400)
        cycles.append({
            'voltage_in_V': np.interp(target, source, charge_v).astype(np.float32),
            'current_in_A': np.interp(target, source, charge_i).astype(np.float32),
            'charge_capacity_in_Ah': np.interp(target, source, charge_q).astype(np.float32),
            'capacity_test_ah': q_discharge if is_capacity_test else None,
        })
    return cycles


def convert_cell(path: Path, output_dir: Path) -> dict:
    frame = pd.read_csv(path, usecols=COLUMNS)
    cycles = extract_cycles(frame)
    references = [(idx, cycle['capacity_test_ah']) for idx, cycle in enumerate(cycles)
                  if cycle['capacity_test_ah'] is not None]
    if len(references) < 2:
        raise ValueError(f'{path.name}: fewer than two complete capacity tests')
    first, last = references[0][0], references[-1][0]
    cycles = cycles[first:last + 1]
    reference_indices = np.array([idx - first for idx, _ in references], dtype=int)
    reference_soh = np.array([capacity / NOMINAL_AH for _, capacity in references], dtype=float)
    soh = np.interp(np.arange(len(cycles)), reference_indices, reference_soh)
    below = np.flatnonzero(reference_soh < 0.8)
    eol_cycle = int(reference_indices[below[0]] + 1) if below.size else None
    record = {
        'cell_id': path.stem,
        'nominal_capacity_in_Ah': NOMINAL_AH,
        'cathode_material': 'NMC',
        'cycle_data': [{k: v for k, v in cycle.items() if k != 'capacity_test_ah'}
                       for cycle in cycles],
        'full_soh_series': soh.astype(np.float32),
        'eol_cycle': eol_cycle,
        'reference_cycle_indices': reference_indices.tolist(),
        'reference_capacity_ah': [float(capacity) for _, capacity in references],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f'{path.stem}.pkl').open('wb') as output:
        pickle.dump(record, output, protocol=pickle.HIGHEST_PROTOCOL)
    return {
        'cell_id': path.stem,
        'n_cycles': len(cycles),
        'n_capacity_tests': len(references),
        'reference_cycle_indices': reference_indices.tolist(),
        'first_capacity_ah': float(references[0][1]),
        'last_capacity_ah': float(references[-1][1]),
        'first_observed_below_80_cycle': eol_cycle,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw-dir', type=Path, default=Path('data/raw/cmu_evtol'))
    parser.add_argument('--output-dir', type=Path, default=Path('data/preprocessed/CMU_EVTOL'))
    args = parser.parse_args()
    paths = sorted(path for path in args.raw_dir.glob('VAH*.csv')
                   if '_impedance' not in path.name)
    if len(paths) != 22:
        raise ValueError(f'Expected 22 cell logs, found {len(paths)}')
    stats = []
    for path in paths:
        result = convert_cell(path, args.output_dir)
        stats.append(result)
        print(result, flush=True)
    (args.output_dir / 'manifest.json').write_text(json.dumps({
        'source': 'https://doi.org/10.1184/R1/14226830',
        'capacity_method': 'discharge-current amp-hour integration on complete C/5 capacity tests',
        'history_q_source': 'original QCharge_mA_h cycler column; point inputs omit Q',
        'soh_method': 'capacity divided by 3.0 Ah; linear interpolation between measured tests',
        'eol_method': 'first complete capacity test below 80% nominal capacity',
        'cells': stats,
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
