"""Verify source bounds, truth isolation, derivatives and homogeneous recovery."""
from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import fields, replace
import io
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace, ModuleType
import unittest

import h5py
import numpy as np
import optuna
import yaml

from Verification_1.data import Problem, arrivals, generate, make_problem, save_inputs, load_inputs
from Verification_1.geometry import load_grid, build_region
from Verification_1.optimization import residual_and_jacobian, observed_seed, fit_event, profile_search

ROOT = Path(__file__).resolve().parents[1]


class HomogeneousVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        cls.config = yaml.safe_load((ROOT / 'config.yaml').read_text())
        cls.grid = load_grid(Path(cls.config['preprocessing']))
        cls.data = generate(cls.grid, cls.config)

    def test_exact_preprocessing_indices_and_geometry(self):
        grid = self.grid
        self.assertEqual(grid.shape, (40, 40, 10))
        np.testing.assert_array_equal(grid.spacing, [2.5, 2.5, 2.5])
        np.testing.assert_array_equal(grid.centers[0, 0, 0], [1.25, 1.25, 1.25])
        np.testing.assert_array_equal(grid.centers[39, 39, 9], [98.75, 98.75, 23.75])
        self.assertAlmostEqual(grid.depth[0, 0, 0], 22.75)

    def test_analytic_eikonal_and_common_medium(self):
        h = np.array([3., 4., 0., 2.])
        times = arrivals(h, np.array([[0., 0., 0.], [3., 4., 10.]]), 5.)
        np.testing.assert_allclose(times, [[3., 4.]], rtol=0, atol=1e-14)
        self.assertEqual(self.data.exact.shape, (100, 10))
        self.assertEqual(len(np.unique(self.data.truth[:, 3])), 100)

    def test_bound_rules_match_original_source_exactly(self):
        module = ModuleType('verification_recorded_bounds');namespace = module.__dict__
        sys.modules[module.__name__] = module
        text = (ROOT / 'provenance/search_bounds_original.txt').read_text()
        text = text.replace('from .hypoinverse import Hypothesis', 'from types import SimpleNamespace as Hypothesis')
        exec(compile(text, 'recorded_search_bounds', 'exec'), namespace)
        grid = SimpleNamespace(origin=self.grid.origin, shape=self.grid.shape, spacing=self.grid.spacing,
                               depth=self.grid.depth, centers=self.grid.centers)
        for level in self.config['noise_ms']:
            for i in (0, 17, 99):
                initial = self.data.initial[i];obs = self.data.observations[level][i]
                event = SimpleNamespace(reference=SimpleNamespace(xyz=initial[:3], t0=initial[3]),
                                        receivers=self.data.stations, observed=obs)
                old = namespace['build_region'](SimpleNamespace(grid=grid), event, self.config)
                new = build_region(self.grid, initial, self.data.stations, obs, self.config)
                for key in ('center', 'radius', 'lower', 'upper', 'time_lower', 'time_upper'):
                    np.testing.assert_array_equal(getattr(old, key), getattr(new, key))

    def test_same_geometry_independent_noise_and_reproducibility(self):
        again = generate(self.grid, self.config)
        np.testing.assert_array_equal(again.truth, self.data.truth)
        np.testing.assert_array_equal(again.initial, self.data.initial)
        for level in self.config['noise_ms']:
            np.testing.assert_array_equal(again.observations[level], self.data.observations[level])
            problem = make_problem(self.grid, self.data, level, self.config)
            np.testing.assert_array_equal(problem.stations, self.data.stations)
            self.assertTrue(all(r.contains(h) for r, h in zip(problem.regions, self.data.truth)))
        self.assertFalse(np.array_equal(self.data.noise[10] / .01, self.data.noise[20] / .02))

    def test_optimizer_problem_has_no_truth_and_truth_changes_cannot_affect_it(self):
        problem = make_problem(self.grid, self.data, 20, self.config)
        self.assertEqual({f.name for f in fields(Problem)}, {'event_ids', 'station_ids', 'stations', 'observed', 'initial', 'regions'})
        altered = replace(self.data, truth=self.data.truth + 123., exact=self.data.exact + 456.)
        other = make_problem(self.grid, altered, 20, self.config)
        for key in ('stations', 'observed', 'initial'):
            np.testing.assert_array_equal(getattr(problem, key), getattr(other, key))
        settings = self.config['search']
        a = fit_event(problem, 0, 5.13, settings)
        b = fit_event(other, 0, 5.13, settings)
        np.testing.assert_array_equal(a.hypothesis, b.hypothesis)
        self.assertEqual(a.loss, b.loss)

    def test_analytic_arrival_jacobian(self):
        p = make_problem(self.grid, self.data, 20, self.config)
        h = p.initial[10];eps = 1e-5
        _, analytic = residual_and_jacobian(h, p.stations, p.observed[10], 5.23)
        for axis in range(4):
            delta = np.eye(4)[axis] * eps
            numeric = (arrivals(h + delta, p.stations, 5.23)[0] - arrivals(h - delta, p.stations, 5.23)[0]) / (2 * eps)
            np.testing.assert_allclose(analytic[:, axis], numeric, rtol=2e-6, atol=2e-9)

    def test_zero_noise_sources_and_algebraic_seed(self):
        problem = make_problem(self.grid, self.data, 0, self.config)
        for i in (0, 19, 99):
            seed = observed_seed(problem.stations, problem.observed[i], 5., problem.initial[i])
            np.testing.assert_allclose(seed, self.data.truth[i], rtol=0, atol=2e-9)
            fit = fit_event(problem, i, 5., self.config['search'])
            np.testing.assert_allclose(fit.hypothesis, self.data.truth[i], rtol=0, atol=2e-8)
            self.assertLess(fit.loss, 1e-18)
            self.assertTrue(all(problem.regions[i].contains(h) for h in fit.inner_proposals))
            self.assertTrue(all(problem.regions[i].contains(h) for h in fit.inner_solutions))

    def test_input_checkpoint_preserves_full_grid_and_noise(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / 'inputs.hd5'
            save_inputs(path, self.grid, self.data, self.config)
            grid, data = load_inputs(path)
            np.testing.assert_array_equal(grid.centers, self.grid.centers)
            np.testing.assert_array_equal(data.truth, self.data.truth)
            with h5py.File(path) as handle:
                self.assertEqual(handle.attrs['unknowns'], 401)
                self.assertEqual(handle.attrs['measurements'], 1000)
                np.testing.assert_array_equal(handle['grid/indices_IJK'][39, 39, 9], [39, 39, 9])
                self.assertEqual(len(np.unique(handle['truth/slowness_s_km'][:])), 1)
            for level in self.config['noise_ms']:
                np.testing.assert_array_equal(data.observations[level], self.data.observations[level])

    def test_independent_sources_and_persistent_outer_resume(self):
        p = make_problem(self.grid, self.data, 0, self.config)
        tiny = replace(p, event_ids=p.event_ids[:2], observed=p.observed[:2], initial=p.initial[:2], regions=p.regions[:2])
        settings = deepcopy(self.config['search'])
        settings.update(coarse_velocity_trials=3, tpe_velocity_trials=1, parabolic_refinement_trials=1,
                        profile_diagnostic_trials=3, inner_trials=2)
        before = tiny.initial.copy()
        with TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            folder = Path(temporary) / 'noise_000_ms'
            first = profile_search(tiny, settings, self.config['diagnostics'], folder)
            a = [(t.number, t.value) for t in first.trials]
            second = profile_search(tiny, settings, self.config['diagnostics'], folder)
            self.assertEqual(a, [(t.number, t.value) for t in second.trials])
            with h5py.File(folder / second.best_trial.user_attrs['file']) as handle:
                self.assertEqual(handle['hypotheses'].shape, (2, 4))
                self.assertEqual(handle['observed_arrivals_s'].shape, (2, 10))
                self.assertTrue(handle.attrs['completed'])
        np.testing.assert_array_equal(tiny.initial, before)


if __name__ == '__main__':
    unittest.main()
