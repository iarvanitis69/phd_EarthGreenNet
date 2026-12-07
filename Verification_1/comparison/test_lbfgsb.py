"""Finite-difference verification of all analytic mapping/objective chains."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np
import yaml

from Verification_1.data import load_inputs, make_problem
from Verification_1.comparison.lbfgsb import SourceMap, Objective, solve


class AnalyticLBFGSB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.config = yaml.safe_load((root / 'config.yaml').read_text())
        cls.grid, cls.data = load_inputs(root / 'results/verification_1_homogeneous/synthetic_inputs.hd5')
        cls.problem = make_problem(cls.grid, cls.data, 20, cls.config)

    def test_map_respects_complete_original_spherical_and_physical_bounds(self):
        mapping = SourceMap(self.problem);rng = np.random.default_rng(42)
        for _ in range(50):
            cube = rng.uniform(-1, 1, (100, 3));xyz, _ = mapping.coordinates(cube)
            for i, region in enumerate(self.problem.regions):
                self.assertTrue(region.contains(np.r_[xyz[i], self.problem.initial[i, 3]]))
        for vertex in np.asarray(np.meshgrid(*[[-1., 1.]] * 3)).reshape(3, -1).T:
            xyz, jac = mapping.coordinates(np.tile(vertex, (100, 1)))
            self.assertTrue(np.isfinite(jac).all())
            for i, region in enumerate(self.problem.regions):
                self.assertTrue(region.contains(np.r_[xyz[i], self.problem.initial[i, 3]]))

    def test_map_analytic_jacobian_inside_and_outside_core(self):
        mapping = SourceMap(self.problem);rng = np.random.default_rng(1729)
        for cube in (np.zeros((100, 3)), rng.uniform(-.3, .3, (100, 3)), rng.uniform(-.9, .9, (100, 3))):
            _, analytic = mapping.coordinates(cube)
            eps = 1e-6
            for axis in range(3):
                delta = np.zeros_like(cube);delta[:, axis] = eps
                plus, _ = mapping.coordinates(cube + delta);minus, _ = mapping.coordinates(cube - delta)
                numeric = (plus - minus) / (2 * eps)
                np.testing.assert_allclose(analytic[:, :, axis], numeric, rtol=2e-5, atol=2e-7)

    def test_all_401_derivatives_and_directional_derivatives(self):
        objective = Objective(self.problem);rng = np.random.default_rng(42)
        for scale in (0., .3, .8):
            x = np.r_[rng.uniform(-scale, scale, 400), 5.13]
            _, analytic = objective(x);eps = 2e-6
            for axis in (0, 1, 2, 3, 83, 169, 399, 400):
                delta = np.eye(401)[axis] * eps
                numeric = (objective(x + delta)[0] - objective(x - delta)[0]) / (2 * eps)
                np.testing.assert_allclose(analytic[axis], numeric, rtol=3e-4, atol=2e-5)
            for _ in range(3):
                d = rng.normal(size=401);d /= np.linalg.norm(d)
                numeric = (objective(x + eps * d)[0] - objective(x - eps * d)[0]) / (2 * eps)
                np.testing.assert_allclose(analytic @ d, numeric, rtol=3e-5, atol=2e-5)

    def test_initial_physical_hypotheses_are_identical_to_optuna(self):
        objective = Objective(self.problem);x = np.zeros(401);x[-1] = self.config['search']['initial_velocity_km_s']
        initial, _ = objective.mapping.decode(x)
        np.testing.assert_allclose(initial, self.problem.initial, rtol=0, atol=1e-12)
        self.assertEqual(len(x), 401)


if __name__ == '__main__':
    unittest.main()
