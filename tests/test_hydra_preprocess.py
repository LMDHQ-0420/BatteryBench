"""Checks for HYDRA's official step labels and capacity integration."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

module_path = Path(__file__).resolve().parents[1] / "src/preprocess/preprocess_HYDRA.py"
spec = importlib.util.spec_from_file_location("hydra", module_path)
hydra = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hydra)
capacity_ah, charge_curve, steps = hydra.capacity_ah, hydra.charge_curve, hydra.steps


class HydraPreprocessTests(unittest.TestCase):
    def test_excel_formatted_step_ranges(self):
        self.assertEqual(steps('03-Jun'), [3])
        self.assertEqual(steps('08-Nov'), [8])
        self.assertEqual(steps('3-6, 42-45'), [3, 42])
        self.assertEqual(steps('1-4,34-37'), [1, 34])

    def test_reference_discharge_amp_hour_integration(self):
        time = np.array([0, 3600, 7200], dtype=float)
        current = np.array([-0.5, -0.5, -0.5], dtype=float)
        self.assertAlmostEqual(capacity_ah(time, current), 1.0)

    def test_charge_curve_keeps_only_charge_voltage_current_capacity(self):
        voltage = np.r_[np.linspace(3.2, 4.2, 100), 3.9, 3.8]
        current = np.r_[np.ones(100), -1, -1]
        capacity = np.r_[np.linspace(0, 2, 100), 0, 0]
        curve = charge_curve(voltage, current, capacity)
        self.assertIsNotNone(curve)
        self.assertEqual(len(curve['voltage_in_V']), 400)
        self.assertAlmostEqual(float(curve['current_in_A'][-1]), 1.0)
        self.assertAlmostEqual(float(curve['charge_capacity_in_Ah'][-1]), 2.0)


if __name__ == '__main__':
    unittest.main()
