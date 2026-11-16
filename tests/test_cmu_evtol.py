"""Capacity labels must come from complete discharge tests, not flight missions."""

import unittest
import importlib.util
import pickle
import tempfile
from unittest.mock import patch
from pathlib import Path

import src.data.cycle_dataset as cycle_dataset
import numpy as np
import pandas as pd

module_path = Path(__file__).resolve().parents[1] / 'src/preprocess/preprocess_CMU_EVTOL.py'
spec = importlib.util.spec_from_file_location('cmu_evtol', module_path)
cmu_evtol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmu_evtol)
extract_cycles, integrate_ah = cmu_evtol.extract_cycles, cmu_evtol.integrate_ah


class CMUEVTOLTests(unittest.TestCase):
    def test_amp_hour_integral_ignores_recording_gaps(self):
        time = np.array([0.0, 10.0, 4000.0, 4010.0])
        current = np.array([-1.0] * 4)
        self.assertTrue(np.isclose(
            integrate_ah(time, current, np.ones(4, dtype=bool)), 20 / 3600,
        ))

    def test_mission_discharge_is_not_a_capacity_label(self):
        def cycle(start, discharge_current):
            charge_time = start + np.arange(11) * 360.0
            discharge_time = charge_time[-1] + 120.0 * np.arange(1, 32)
            return pd.DataFrame({
                'time_s': np.r_[charge_time, discharge_time],
                'Ecell_V': np.r_[np.linspace(3.5, 4.2, 11), np.linspace(4.2, 2.5, 31)],
                'I_mA': np.r_[np.full(11, 1000.0), np.full(31, discharge_current)],
                'QCharge_mA_h': np.r_[np.linspace(0, 1000, 11), np.zeros(31)],
                'Ns': np.r_[np.zeros(11, dtype=int), np.ones(31, dtype=int)],
            })

        frame = pd.concat([cycle(0, -600.0), cycle(10000, -5000.0)], ignore_index=True)
        cycles = extract_cycles(frame)
        self.assertEqual(len(cycles), 2)
        self.assertTrue(np.isclose(cycles[0]['capacity_test_ah'], 0.62))
        self.assertIsNone(cycles[1]['capacity_test_ah'])
        self.assertTrue(all(len(cycle['voltage_in_V']) == 400 for cycle in cycles))
        self.assertAlmostEqual(float(cycles[0]['charge_capacity_in_Ah'][-1]), 1.0)


    def test_rul_uses_measured_threshold_cycle(self):
        curve = {
            'voltage_in_V': [3.5, 3.7, 3.9, 4.1, 4.2],
            'current_in_A': [1.0] * 5,
            'charge_capacity_in_Ah': [0.1, 0.3, 0.5, 0.7, 0.9],
        }
        cell = {
            'cell_id': 'synthetic', 'nominal_capacity_in_Ah': 1.0,
            'cycle_data': [curve] * 3,
            'full_soh_series': [1.0, 0.79, 0.7],
            'eol_cycle': 3,
        }
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'synthetic.pkl'
            with source.open('wb') as output:
                pickle.dump(cell, output)
            with patch.object(cycle_dataset, 'CACHE_DIR', Path(directory) / 'cache'):
                dataset = cycle_dataset.RULDataset('', pkl_files=[str(source)], early_cycle=1)
            self.assertEqual(dataset.n_batteries, 1)
            self.assertEqual(dataset[0]['eol'].item(), 3.0)


if __name__ == '__main__':
    unittest.main()
