"""Run on a CUDA host; independent numerical array solver, no neural model."""
from copy import deepcopy
from dataclasses import replace
import unittest
import numpy as np
import torch

from eikonal_inversion.config import DEFAULTS
from eikonal_inversion.objective import Objective
from eikonal_inversion.verification import synthetic_grid, synthetic_events, check_gradient


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA device unavailable')
class CudaTests(unittest.TestCase):
    def test_cpu_cuda_predictions_adjoint_and_finite_differences(self):
        grid = synthetic_grid((3, 4, 3))
        events = synthetic_events(grid, count=2)
        a = np.random.default_rng(42).normal(0, .3, grid.shape)
        values = []
        for device in ('cpu', 'gpu'):
            config = deepcopy(DEFAULTS); config['device'] = device
            objective = Objective(grid, events, config)
            try:
                values.append(objective.evaluate(a, .013, .021))
                if device == 'gpu':
                    self.assertTrue(check_gradient(objective, a, config)['passed'])
            finally: objective.close()
        np.testing.assert_allclose(values[0].gradient, values[1].gradient, atol=1e-10, rtol=1e-8)
        for first, second in zip(values[0].predicted, values[1].predicted):
            np.testing.assert_allclose(first, second, atol=1e-10, rtol=1e-8)

    def test_partial_batches_ragged_receivers_and_cached_tape(self):
        grid = synthetic_grid((3, 4, 3))
        events = synthetic_events(grid, count=5)
        first = events[0]
        events[0] = replace(first, source=first.receivers[0].copy())
        event = events[1]
        i, j = np.triu_indices(3, 1)
        events[1] = replace(event, stations=event.stations[:3], receivers=event.receivers[:3],
                            pair_i=i, pair_j=j, observed=np.zeros(len(i)))
        a = np.random.default_rng(42).normal(0, .3, grid.shape)
        reference = Objective(grid, events, deepcopy(DEFAULTS))
        try: expected = reference.evaluate(a, .013, .021)
        finally: reference.close()
        for batch in (1, 2, 4, 32):
            cfg = deepcopy(DEFAULTS); cfg['device'] = 'gpu'; cfg['solver']['gpu_batch_size'] = batch
            objective = Objective(grid, events, cfg)
            try:
                result = objective.evaluate(a, .013, .021)
                self.assertEqual(objective.solve_count, len(events))
                np.testing.assert_allclose(result.gradient, expected.gradient, rtol=1e-8, atol=1e-10)
                self.assertAlmostEqual(result.metrics['total'], expected.metrics['total'], places=12)
                forward = objective.evaluate(a, .013, .021, gradient=False)
                self.assertAlmostEqual(forward.metrics['arrival'], result.metrics['arrival'], places=12)
                if batch == 2: self.assertTrue(check_gradient(objective, a, cfg)['passed'])
            finally: objective.close()

    def test_station_mode_pullback_and_memory_cap(self):
        grid = synthetic_grid((3, 4, 3))
        events = synthetic_events(grid, count=3)
        a = np.random.default_rng(42).normal(0, .3, grid.shape)
        cfg = deepcopy(DEFAULTS)
        cpu = Objective(grid, events, cfg, mode='stations')
        try: expected = cpu.evaluate(a, .013, .021)
        finally: cpu.close()
        cfg['device'] = 'gpu'; cfg['solver'].update(gpu_batch_size=64, memory_budget_mb=1.)
        gpu = Objective(grid, events, cfg, mode='stations')
        try:
            self.assertLess(gpu.gpu_backend.batch_size, len(gpu.groups))
            result = gpu.evaluate(a, .013, .021)
            np.testing.assert_allclose(result.gradient, expected.gradient, rtol=1e-8, atol=1e-10)
            for first, second in zip(result.predicted, expected.predicted):
                np.testing.assert_allclose(first, second, rtol=1e-9, atol=1e-10)
        finally: gpu.close()


if __name__ == '__main__': unittest.main()
