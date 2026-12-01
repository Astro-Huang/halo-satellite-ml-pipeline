"""Golden-data checks using the included real checkpoint example."""

import csv
import json
from pathlib import Path
import unittest

try:
    import numpy as np
    import torch
except ImportError:
    np = torch = None


@unittest.skipIf(torch is None, "optional NumPy/PyTorch dependencies are not installed")
class CheckpointExample(unittest.TestCase):
    def setUp(self):
        from halo_mass.predict import predict_rows
        self.predict_rows = predict_rows
        self.path = Path(__file__).resolve().parents[1] / "examples/ml_n10"
        with (self.path / "features.csv").open(encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        self.scaler = json.loads((self.path / "scaler.json").read_text())
        torch.set_num_threads(2)

    def test_predictions_match_original_saved_values(self):
        delta, _, mass = self.predict_rows(self.rows, self.scaler, self.path / "model.pt")
        expected = np.array([float(r["expected_delta_log10_mass"]) for r in self.rows])
        np.testing.assert_allclose(delta, expected, rtol=0, atol=1e-5)
        self.assertTrue(np.all(np.isfinite(mass) & (mass > 0)))

    def test_rejects_wrong_tracer_count(self):
        row = dict(self.rows[0], n_tracers="5")
        with self.assertRaisesRegex(ValueError, "tracer count"):
            self.predict_rows([row], self.scaler, self.path / "model.pt")


if __name__ == "__main__":
    unittest.main()
