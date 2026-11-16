"""Audit whether RoboBATT provides complete charge cycles and capacity labels."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'data/raw/robobatt/robobatt_full_release_v1.0.0.zip'
OUTPUT = ROOT / 'results/external/robobatt/eligibility.json'
CONDITIONS = ('condition_a_repetitive_dual_arm', 'condition_b_multijoint_chassis')


def charge_runs(current: pd.Series) -> tuple[int, float]:
    positive = (pd.to_numeric(current, errors='coerce').fillna(0).to_numpy() > 0)
    changes = np.diff(np.r_[False, positive, False].astype(np.int8))
    lengths = np.flatnonzero(changes == -1) - np.flatnonzero(changes == 1)
    return len(lengths), float(max(lengths, default=0) / 10)


def main() -> None:
    records = []
    with ZipFile(ARCHIVE) as archive:
        for condition in CONDITIONS:
            name = f'robobatt_full_release_v1.0.0/{condition}/battery_bms_10hz_zoh.csv.gz'
            with archive.open(name) as source, gzip.GzipFile(fileobj=source) as decoded:
                frame = pd.read_csv(decoded)
            for pack in (0, 1):
                prefix = f'pack{pack}.battery_bms_'
                reported_soh = pd.to_numeric(frame[prefix + 'soh'], errors='coerce')
                runs, longest = charge_runs(frame[prefix + 'charge_current'])
                records.append({
                    'condition': condition,
                    'pack': pack,
                    'rows': len(frame),
                    'reported_bms_soh_values': sorted(reported_soh.dropna().unique().tolist()),
                    'nonzero_charge_runs': runs,
                    'longest_nonzero_charge_run_s': longest,
                })
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({
        'source': 'https://doi.org/10.5281/zenodo.21853137',
        'archive': ARCHIVE.name,
        'eligible_for_current_soh_point_soh_traj_rul': False,
        'reason': 'No complete charge curves or independent capacity-test/EOL labels; '
                  'reported BMS SOH is constant within each short recording.',
        'conditions': records,
    }, indent=2) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
