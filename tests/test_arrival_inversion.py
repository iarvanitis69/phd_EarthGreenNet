"""Independent numerical, HDF5 input, leakage, checkpoint and workflow checks."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import yaml

from eikonal_inversion.config import DEFAULTS, load_config
from eikonal_inversion.data import load_grid, read_arrivals, split_events
from eikonal_inversion.objective import Objective, regularization
from eikonal_inversion.solver import Solver
from eikonal_inversion.verification import synthetic_grid, synthetic_events, check_gradient


def put_json(group, name, value):
    group.create_dataset(name, data=json.dumps(value, indent=2).splitlines(), dtype=h5py.string_dtype())


def preprocessing_fixture(folder: Path) -> None:
    grid = synthetic_grid((3, 4, 3))
    extent = grid.spacing*grid.shape
    corners = {}
    for z, level, depth in [(0., 'bottom', 1.), (extent[2], 'top', 1.-extent[2])]:
        for x, y, name in [(0, 0, 'SW'), (extent[0], 0, 'SE'), (0, extent[1], 'NW'), (extent[0], extent[1], 'NE')]:
            corners[level+'_'+name] = dict(local=list(map(float, [x, y, z])), geo=[36, 25, float(depth)])
    cfg = dict(STUDY_AREA=dict(corners=corners), velocity_model='a_different_model',
               velocity_model_valianatos=dict(depth_bin_edges_km=[0, 2], Vp=[5.]))
    (folder/'config.yaml').write_text(yaml.safe_dump(cfg))
    with h5py.File(folder/'voxel_info.hd5', 'w') as f:
        g = f.create_group('collections/voxel_info/records')
        for index in np.ndindex(grid.shape):
            name = ','.join(map(str, index))
            put_json(g, name+'.json', dict(data=dict(value=dict(voxel=name, coords=grid.centers[index].tolist()))))
        put_json(f.require_group('collections/voxel_info/metrics'), 'metrics.json', dict(header=dict(number_of_voxels=grid.reference.size)))
    events = synthetic_events(grid, count=18)
    true_a = .8*np.sin(grid.centers[..., 0]*4)*np.cos(grid.centers[..., 1]*3)
    s = regularization(true_a, grid)[0]
    solver = Solver(grid.shape, grid.origin, grid.spacing)
    with h5py.File(folder/'boundaries.hd5', 'w') as f:
        included = f.create_group('collections/boundaries/events/included')
        for index, event in enumerate(events):
            group = included.create_group(event.id)
            # Deliberately omit event origin time: it is not an input dependency.
            put_json(group, 'event.json', dict(data=dict(included=dict(cart=event.source.tolist()))))
            times = solver.sample(solver.solve(s, event.source), event.receivers, event.source)
            anchor = datetime(2020, 1, 1, tzinfo=timezone.utc)+timedelta(days=index)
            for sid, xyz, time in zip(event.stations, event.receivers, times):
                value = dict(station=sid, cart=xyz.tolist(), station_p_arrival=dict(time=(anchor+timedelta(seconds=float(time))).isoformat(), reliable=True))
                put_json(group, sid+'.json', dict(type='station', data=dict(included=value)))
    with h5py.File(folder/'tensor_data.hd5', 'w') as f:
        for name, ids in [('training_set', events[:14]), ('validation_set', events[14:16]),
                          ('test_set', events[16:]), ('pilot_training_set', events[:2])]:
            group = f.create_group(name)
            for event in ids: group.create_group(event.id)


class NumericalTests(unittest.TestCase):
    def setUp(self):
        self.config = deepcopy(DEFAULTS)

    def test_standalone_configuration_and_legacy_snapshot(self):
        from eikonal_inversion.config import PROJECT_CONFIG, merge
        self.assertEqual(PROJECT_CONFIG.name, 'eikonal_inversion.yaml')
        expected = merge(DEFAULTS, yaml.safe_load(PROJECT_CONFIG.read_text()))
        expected['device'] = str(expected['device']).lower()
        self.assertEqual(load_config(None), expected)
        shared = yaml.safe_load((PROJECT_CONFIG.parents[1]/'phd_configuration/config.yaml').read_text())
        self.assertNotIn('eikonal_inversion', shared)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'eikonal_inversion.yaml'
            path.write_text('device: gpu\npilot:\n  max_iterations: 7\n')
            self.assertEqual(load_config(path)['device'], 'gpu')
            self.assertEqual(load_config(path)['pilot']['max_iterations'], 7)
            path.write_text(yaml.safe_dump(dict(eikonal_inversion=self.config, BASE_DIR='/legacy')))
            self.assertEqual(load_config(path), self.config)

    def test_layout_compatibility_is_bound_to_exact_current_code(self):
        from eikonal_inversion.layout import code_signature_matches
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'layout.json'
            path.write_text(json.dumps(dict(current_code_signature='current', legacy_code_signatures=['old-layout'])))
            self.assertTrue(code_signature_matches('old-layout', 'current', path))
            self.assertFalse(code_signature_matches('unknown', 'current', path))
            self.assertFalse(code_signature_matches('old-layout', 'changed-implementation', path))

    def test_optional_cuda_batch_setting_preserves_legacy_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'config.yaml'
            path.write_text('device: gpu\n')
            self.assertNotIn('gpu_batch_size', load_config(path)['solver'])
            path.write_text('solver:\n  gpu_batch_size: 16\n')
            self.assertEqual(load_config(path)['solver']['gpu_batch_size'], 16)
            path.write_text('solver:\n  gpu_batch_size: 0\n')
            with self.assertRaises(ValueError): load_config(path)

    def test_launcher_resolves_imports_and_configuration_from_other_directory(self):
        import subprocess, sys
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('eikonal_inversion', 'eikonal_fnn'):
                launcher = root/name/(name+'.py')
                result = subprocess.run([sys.executable, str(launcher), '--help'], cwd=tmp, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                code = ('import runpy; runpy.run_path('+repr(str(launcher))+'); '
                        'from '+name+'.config import load_config; load_config(None)')
                result = subprocess.run([sys.executable, '-c', code], cwd=tmp, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_chain_rule_both_stations_and_event_weighting(self):
        grid = synthetic_grid((3, 4, 3))
        events = synthetic_events(grid, count=2)
        objective = Objective(grid, events, self.config)
        try:
            a = np.random.default_rng(42).normal(0, .3, grid.shape)
            report = check_gradient(objective, a, self.config)
            self.assertTrue(report['passed'], report)
            evaluation = objective.evaluate(a)
            expected = np.mean([np.mean(r*r) for r in evaluation.residuals])
            self.assertAlmostEqual(expected, evaluation.metrics['arrival'], places=14)
            # Rigid clock shifts within an event leave observed differences unchanged.
            shifted = [e.arrival_relative+1e5 for e in events]
            for e, time in zip(events, shifted):
                np.testing.assert_array_equal(time[e.pair_i]-time[e.pair_j], e.observed)
        finally: objective.close()

    def test_reference_sigmoid_and_unique_neighbors(self):
        grid = synthetic_grid((2, 3, 4))
        a = np.arange(24, dtype=float).reshape(grid.shape)/7
        _, _, spatial, prior, grad, _ = regularization(a, grid)
        differences = np.concatenate([np.diff(a, axis=k).ravel() for k in range(3)])
        self.assertAlmostEqual(spatial, np.mean(differences**2))
        self.assertAlmostEqual(grad.sum(), 0.)
        np.testing.assert_allclose(regularization(np.zeros(grid.shape), grid)[0], grid.reference)
        self.assertEqual(regularization(np.zeros(grid.shape), grid)[3], 0.)
        self.assertGreater(prior, 0.)

    def test_refined_map_adjoint_and_domain(self):
        grid = synthetic_grid((3, 2, 4))
        solver = Solver(grid.shape, grid.origin, grid.spacing, 2)
        rng = np.random.default_rng(3)
        x, y = rng.normal(size=grid.shape), rng.normal(size=solver.shape)
        self.assertAlmostEqual(np.sum(solver.nodes(x)*y), np.sum(x*solver.cells_adjoint(y)), places=12)
        with self.assertRaises(ValueError): solver.solve(grid.reference, np.array([-1., 0, 0]))

    def test_input_schema_and_preserved_event_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp); preprocessing_fixture(folder)
            grid = load_grid(folder, self.config['bounds'])
            events, audit = read_arrivals(folder, grid)
            splits, report = split_events(folder, events, 42, .1)
            self.assertEqual(len(events), 18)
            self.assertEqual(audit['counts'], {})
            self.assertEqual(report['preserved_event_counts'], dict(training=14, validation=2, test=2))
            self.assertFalse(set(splits['training']) & set(splits['validation']))
            self.assertTrue(set(splits['pilot']) <= set(splits['training']))
            self.assertEqual(len(events[0].observed), 28)
            np.testing.assert_allclose(grid.reference, .2)
            # No frequency fields are present anywhere in this fixture.
            import subprocess, sys
            subprocess.run([sys.executable, '-c', 'import eikonal_inversion.workflow; import sys; assert "earthgreen.model" not in sys.modules'], check=True)

    def test_reject_outside_and_unreliable_picks_without_clipping(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp); preprocessing_fixture(folder)
            with h5py.File(folder/'boundaries.hd5', 'a') as f:
                group = f['collections/boundaries/events/included/synthetic_0']
                del group['S0.json']; del group['S1.json']
                put_json(group, 'S0.json', dict(type='station', data=dict(included=dict(station='S0', cart=[99, 99, 99], station_p_arrival=dict(reliable=True, time='2020-01-01T00:00:00Z')))))
                put_json(group, 'S1.json', dict(type='station', data=dict(included=dict(station='S1', cart=[.2, .2, .2], station_p_arrival=dict(reliable=False, time='2020-01-01T00:00:00Z')))))
            grid = load_grid(folder, self.config['bounds'])
            events, audit = read_arrivals(folder, grid)
            self.assertEqual(audit['counts']['station_outside_grid_or_invalid'], 1)
            self.assertEqual(audit['counts']['missing_or_unreliable_station_P_pick'], 1)
            event = next(e for e in events if e.id == 'synthetic_0')
            self.assertEqual(len(event.stations), 6)
            self.assertEqual(event.n_pairs, 15)


class WorkflowTest(unittest.TestCase):
    def test_gates_full_synthetic_workflow_and_resume(self):
        from eikonal_inversion.workflow import Run, Stopped
        from eikonal_inversion.storage import save_checkpoint
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); folder = root/'preprocessing'; folder.mkdir()
            preprocessing_fixture(folder)
            config = deepcopy(DEFAULTS)
            config['pilot']['max_iterations'] = 2
            config['optuna'].update(trials=2, max_iterations=2)
            config['training']['max_iterations'] = 2
            config['diagnostics']['sensitivity_probes'] = 2
            config_path = root/'config.yaml'
            config_path.write_text(yaml.safe_dump(dict(eikonal_inversion=config)))
            run = Run(folder, config_path)
            run_folder = run.folder
            try:
                with self.assertRaises(RuntimeError): run.pilot()
                run.verify()
                def stop_after_checkpoint(folder, a, iteration, metrics):
                    save_checkpoint(folder, a, iteration, metrics)
                    if iteration == 1: raise Stopped('Synthetic interruption after accepted iterate')
                with patch('eikonal_inversion.workflow.save_checkpoint', side_effect=stop_after_checkpoint):
                    with self.assertRaises(Stopped): run.pilot()
                self.assertFalse(run.complete('pilot'))
                with np.load(run_folder/'pilot/checkpoint.npz') as checkpoint:
                    self.assertEqual(int(checkpoint['iteration']), 1)
                run.pilot()
                with patch('eikonal_inversion.workflow.save_checkpoint', side_effect=stop_after_checkpoint):
                    with self.assertRaises(Stopped): run.tune()
                self.assertFalse(run.complete('optuna'))
                run.tune()
                trials = json.loads((run_folder/'optuna/trials.json').read_text())
                self.assertEqual([t['trial'] for t in trials], [0, 1])
                self.assertTrue(all(t['state'] == 'COMPLETE' for t in trials))
                run.train()
                run.assess('test')
                self.assertTrue(run.complete('test'))
                with h5py.File(run_folder/'training/result.hd5') as f:
                    self.assertEqual(f['model/final_a'].shape, (3, 4, 3))
                    self.assertIn('data_sensitivity_diag_JtWJ', f['diagnostics'])
                with h5py.File(run_folder/'test/result.hd5') as f:
                    metadata = json.loads(f.attrs['metadata_json'])
                    self.assertFalse(metadata['optimizer_used'])
                trials_before = (run_folder/'optuna/trials.json').read_text()
            finally: run.close()
            resumed = Run(folder, run_dir=run_folder)
            try:
                resumed.execute('all')
                self.assertEqual(trials_before, (run_folder/'optuna/trials.json').read_text())
            finally: resumed.close()


if __name__ == '__main__': unittest.main()
