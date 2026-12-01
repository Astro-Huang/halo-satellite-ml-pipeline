"""Scientific checks that run without the unavailable ML dependencies."""

import math
import unittest

from halo_mass.physics import estimate, features, G_DYN
from halo_mass.diagnostics import summarize


class PhysicsChecks(unittest.TestCase):
    def test_analytic_pair_and_units(self):
        # +/-100 km/s at 100 kpc: sigma=100 and mean=0. The radius is 0.1 Mpc.
        out = estimate([100, 100], [-100, 100])
        expected = 16 / math.pi / G_DYN * 100**2 * 0.1
        self.assertAlmostEqual(out["mass_pme_msun"] / expected, 1)
        self.assertEqual(out["sigma_v_kms"], 100)
        self.assertEqual(out["mean_v_kms"], 0)
        self.assertEqual(len(out["features"]), 5)

    def test_velocity_convention_and_scaling(self):
        base = estimate([50, 200], [50, 100])
        reversed_v = estimate([50, 200], [-50, -100])
        self.assertEqual(base["features"], reversed_v["features"])
        scaled = estimate([150, 600], [100, 200])
        self.assertAlmostEqual(scaled["mass_pme_msun"] / base["mass_pme_msun"], 12)
        # Constant host-relative velocities still contribute to the estimator.
        constant = estimate([100, 100], [100, 100])
        self.assertGreater(constant["mass_pme_msun"], 0)
        self.assertEqual(constant["sigma_v_kms"], 0)

    def test_r0_mass_feature_relation(self):
        a = features(10, 1e12, 100, -20)
        b = features(10, 1e15, 100, 20)
        self.assertAlmostEqual(b[1] - a[1], 1)
        self.assertEqual(b[2] - a[2], 3)
        self.assertEqual(a[4], b[4])

    def test_invalid_inputs(self):
        for r, v in [([], []), ([1], []), ([-1], [1]),
                     ([float("nan")], [1]), ([1], [float("inf")]), ([1], [0])]:
            with self.subTest(r=r, v=v), self.assertRaises(ValueError):
                estimate(r, v)

    def test_mass_metrics(self):
        # Ratios 10 and 0.1: +/-1 dex, zero bias, unit RMSE and scatter.
        result = summarize([(100, 10), (1, 10)])
        self.assertEqual(result["bias_dex"], 0)
        self.assertEqual(result["rmse_dex"], 1)
        self.assertEqual(result["std_dex_ddof0"], 1)


if __name__ == "__main__":
    unittest.main()
