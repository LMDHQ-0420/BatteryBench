"""Audit RoboBATT current integration and suitability for BatteryBench tasks."""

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


def main() -> None:
    records = []
    with ZipFile(ARCHIVE) as archive:
        for condition in CONDITIONS:
            name = f'robobatt_full_release_v1.0.0/{condition}/battery_bms_10hz_zoh.csv.gz'
            with archive.open(name) as source, gzip.GzipFile(fileobj=source) as decoded:
                frame = pd.read_csv(decoded)
            for pack in (0, 1):
                prefix = f'pack{pack}.battery_bms_'
                current = pd.to_numeric(frame[prefix + 'output_current'], errors='coerce')
                soc = pd.to_numeric(frame[prefix + 'soc'], errors='coerce')
                soh = pd.to_numeric(frame[prefix + 'soh'], errors='coerce')
                first_zero = np.flatnonzero(soc.to_numpy() == 0)
                records.append({
                    'condition': condition,
                    'pack': pack,
                    'nominal_capacity_Ah': 17.0,
                    'observed_discharge_throughput_Ah': float(current.fillna(0).clip(lower=0).sum() / 36000),
                    'soc_start_pct': float(soc.dropna().iloc[0]),
                    'soc_end_pct': float(soc.dropna().iloc[-1]),
                    'output_current_at_first_zero_soc_A': float(current.iloc[first_zero[0]]) if len(first_zero) else None,
                    'reported_bms_soh_values': sorted(soh.dropna().unique().tolist()),
                })
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({
        'source': 'https://doi.org/10.5281/zenodo.21853137',
        'archive': ARCHIVE.name,
        'amp_hour_integration': 'possible for observed pack discharge throughput; 10 Hz rows are zero-order-held BMS reports',
        'eligible_for_current_soh_point_soh_traj_rul': False,
        'reason': 'No complete charging V/I histories or longitudinal aging/EOL labels. '
                  'BMS SOC reaches zero while output current remains positive, so the observed '
                  'discharge throughput is not an independently verified full-discharge capacity.',
        'conditions': records,
    }, indent=2) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
