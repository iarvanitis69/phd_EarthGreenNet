"""Coordinate FNN gradients, immutable reference initialization and paired workflow."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
import yaml

from eikonal_inversion.config import DEFAULTS as PHYSICAL_DEFAULTS
from eikonal_inversion.objective import Objective, regularization
from eikonal_inversion.verification import synthetic_grid, synthetic_events
from eikonal_fnn.config import DEFAULTS
from eikonal_fnn.model import CoordinateFNN, AdjointLoss, LossContext, parameter_count, verify_network_gradients
from tests.test_arrival_inversion import preprocessing_fixture


class FNNNumerics(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_exact_reference_and_only_weights_biases(self):
        grid = synthetic_grid()
        model = CoordinateFNN(grid, [128, 128, 128], 'tanh', 42)
        field = model().detach().numpy()
        np.testing.assert_array_equal(field, np.zeros(grid.shape))
        np.testing.assert_allclose(regularization(field, grid)[0], grid.reference, rtol=0, atol=1e-16)
        self.assertEqual(parameter_count(model), 33665)
        self.assertTrue(all(name.endswith(('weight', 'bias')) for name, _ in model.named_parameters()))
        self.assertFalse(model.coordinates.requires_grad)
        self.assertTrue(bool((model.coordinates.abs() <= 1).all()))

    def test_network_gradients_every_layer_and_original_unchanged(self):
        grid = synthetic_grid((3, 4, 3))
        objective = Objective(grid, synthetic_events(grid, count=2), deepcopy(PHYSICAL_DEFAULTS))
        model = CoordinateFNN(grid, [5, 5], 'tanh', 42)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        try:
            report = verify_network_gradients(model, objective)
            self.assertTrue(report['passed'], report)
            for name, value in model.state_dict().items(): torch.testing.assert_close(value, before[name], rtol=0, atol=0)
            # A zero output layer initially blocks hidden gradients. After its
            # first update, hidden-layer gradients must become nonzero.
            optimizer = torch.optim.Adam(model.parameters(), lr=.01)
            hidden_norm = None
            for _ in range(2):
                optimizer.zero_grad()
                loss = AdjointLoss.apply(model(), LossContext(objective))[0]
                loss.backward()
                hidden_norm = float(model.layers[0].weight.grad.norm())
                optimizer.step()
            self.assertGreater(hidden_norm, 0.)
        finally: objective.close()

    def test_custom_backward_arbitrary_three_loss_weights(self):
        grid = synthetic_grid((2, 2, 2))
        objective = Objective(grid, synthetic_events(grid, count=1), deepcopy(PHYSICAL_DEFAULTS))
        rng = np.random.default_rng(42)
        a = torch.tensor(rng.normal(0, .3, grid.shape), dtype=torch.float64, requires_grad=True)
        try:
            values = AdjointLoss.apply(a, LossContext(objective))
            (values*values.new_tensor([.7, .04, .09])).sum().backward()
            ev = objective.evaluate(a.detach().numpy(), .04/.7, .09/.7)
            np.testing.assert_allclose(a.grad.numpy(), .7*ev.gradient, rtol=1e-12, atol=1e-12)
        finally: objective.close()


class FNNPairedWorkflow(unittest.TestCase):
    def test_common_lambdas_splits_resume_optuna_and_frozen_test(self):
        from eikonal_inversion.workflow import Run as DirectRun
        from eikonal_fnn.workflow import Run, Stopped
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); preprocessing = root/'preprocessing'; preprocessing.mkdir()
            preprocessing_fixture(preprocessing)
            physical = deepcopy(PHYSICAL_DEFAULTS)
            physical['pilot']['max_iterations'] = 2
            physical['optuna'].update(trials=1, max_iterations=2)
            physical['training']['max_iterations'] = 2
            physical['diagnostics']['sensitivity_probes'] = 1
            physical_path = root/'physical.yaml'; physical_path.write_text(yaml.safe_dump(physical))
            direct = DirectRun(preprocessing, physical_path)
            try: direct.execute('all'); baseline = direct.folder
            finally: direct.close()
            baseline_files = {p: p.read_bytes() for p in baseline.rglob('*') if p.is_file()}
            cfg = deepcopy(DEFAULTS)
            cfg.update(inversion_config=str(physical_path), baseline_run=str(baseline), hidden_layers=[5, 5], epochs=3,
                       learning_rate=.02, lambda1=17., lambda2=19.)
            cfg['optuna'].update(enabled=True, trials=1, epochs=2, widths=[4], depths=[1], tune_regularization=True)
            path = root/'eikonal_fnn.yaml'; path.write_text(yaml.safe_dump(cfg))
            run = Run(preprocessing, path)
            try:
                self.assertEqual(run.splits, json.loads((baseline/'datasets.json').read_text()))
                self.assertEqual(run.lambdas, (0., 0.))  # inherited baseline; YAML overrides cannot bias primary comparison
                with self.assertRaises(RuntimeError): run.train()
                run.verify()
                original_checkpoint = run.checkpoint
                def stop(folder, model, optimizer, epoch, settings):
                    original_checkpoint(folder, model, optimizer, epoch, settings)
                    if epoch == 1: raise Stopped('Synthetic interruption')
                with patch.object(run, 'checkpoint', side_effect=stop):
                    with self.assertRaises(Stopped): run.train()
                self.assertFalse(run.complete('training'))
                run.train()
                with self.assertRaises(RuntimeError): run.assess()  # do not expose test before tuning finishes
                run.tune(); run.train(True)
                checkpoint = (run.folder/'training/checkpoint.pt').read_bytes()
                run.assess(); run.compare()
                self.assertEqual(checkpoint, (run.folder/'training/checkpoint.pt').read_bytes())
                self.assertTrue(run.complete('comparison'))
                comparison = json.loads((run.folder/'comparison/results.json').read_text())
                self.assertEqual(len(comparison), 9)
                primary = [r for r in comparison if r['experiment'] == 'common_regularization']
                self.assertTrue(all(r['lambda1'] == 0 and r['lambda2'] == 0 for r in primary))
                with h5py.File(run.folder/'training/result.hd5') as handle:
                    self.assertIn('FNN weights', handle.attrs['parameters'])
                    self.assertEqual(handle['model/final_a'].shape, (3, 4, 3))
                    self.assertIn('network', handle)
                trial_bytes = (run.folder/'optuna/trials.json').read_bytes()
                output = run.folder
            finally: run.close()
            resumed = Run(preprocessing, run_dir=output)
            try:
                resumed.execute('all')
                self.assertEqual(trial_bytes, (output/'optuna/trials.json').read_bytes())
            finally: resumed.close()
            for file, contents in baseline_files.items(): self.assertEqual(file.read_bytes(), contents)


if __name__ == '__main__': unittest.main()
