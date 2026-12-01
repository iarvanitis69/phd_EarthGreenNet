"""Check event isolation, objective scaling and persistent Optuna trial execution."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import optuna
import torch
import yaml

from earthgreen.data import Ray, load_rays
from earthgreen.diagnose_gradients import sha256
from earthgreen.model import EarthGreenNet
from earthgreen.tune import evaluate, main, split_events, train_epoch
from earthgreen.__main__ import main as train_main
from earthgreen.diagnose_gradients import main as diagnostic_main


class TuningTests(unittest.TestCase):
    def test_event_split_is_disjoint_complete_and_reproducible(self):
        names = [f'e{i}' for i in range(20)]
        train, valid = split_events(names, .2, 42)
        self.assertEqual(len(train), 16)
        self.assertEqual(len(valid), 4)
        self.assertFalse(set(train) & set(valid))
        self.assertEqual(set(train) | set(valid), set(names))
        self.assertEqual((train, valid), split_events(reversed(names), .2, 42))
        with self.assertRaises(ValueError):
            split_events(['only-one'], .2, 42)

    def test_training_ignores_validation_observations(self):
        a = Ray('train', 'A', np.array([0]), np.array([2.]), np.array([1., 2.]),
                np.ones(2, complex), np.ones(2, bool), 1, 'L')
        b = Ray('train', 'B', np.array([0]), np.array([1.]), np.array([1., 2.]),
                np.ones(2, complex), np.ones(2, bool), 1, 'L')
        tensors = {id(r): tuple(torch.from_numpy(v) for v in (r.indices, r.lengths, r.frequencies, r.phase)) for r in (a, b)}
        group = {'train': [(a, b, np.array([0, 1]), np.array([0, 1]))]}
        model = EarthGreenNet([.1], [.4], [.2], [])
        initial = model.a.detach().clone()
        before = evaluate(model, group, tensors)
        self.assertEqual(before['samples'], 2)
        self.assertEqual(before['cross_mean'], before['cross_sum'] / 2)
        self.assertIsNone(model.a.grad)
        self.assertTrue(torch.equal(model.a, initial))
        group['other'] = [(a, b, np.array([0]), np.array([0]))]
        expected_mean = evaluate(model, group, tensors)['cross_mean']
        optimizer = torch.optim.Adam(model.parameters(), lr=.01)
        record = train_epoch(model, optimizer, group, tensors, 10, 100)
        self.assertAlmostEqual(record['cross'], expected_mean)
        self.assertFalse(torch.equal(model.a, initial))
        grad = model.a.grad.clone()
        evaluate(model, group, tensors)
        self.assertTrue(torch.equal(model.a.grad, grad))

    def test_study_execution_resume_and_reference_preservation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / 'input.hd5'
            with h5py.File(data, 'w') as f:
                for n in range(5):
                    event = f'e{n}'
                    included = f.create_group(f'collections/create_input_tensor_files/events/included/{event}')
                    for station, lengths in (('A', [2., 1.]), ('B', [1., 3.])):
                        included.create_dataset(station + '.json', data=[0])
                        g = f.create_group(f'files/run/{event}/{station}/{station}_FNN.npz')
                        g.attrs.update(status='complete', phase_available=True,
                                       coordinate_frame='study_area_cartesian', coordinate_units='km', Lk_units='km',
                                       frequency_units='Hz', fft_phase_rule='common_utc_reference_rfft_v2',
                                       time_reference_ns=1, phase_component='L')
                        g.create_dataset('voxel_id', data=['0,0,0', '1,0,0'], dtype=h5py.string_dtype())
                        for key, values in dict(tensor=[[0., 0., 0.], [1., 0., 0.]], Lk=lengths,
                                                freqs=[1., 2.], D_phase=np.exp(1j*np.array([.1*n,.2*n])),
                                                phase_defined_mask=[True, True], fnn_frequency_mask=[True, True]).items():
                            g.create_dataset(key, data=values)
            with h5py.File(data, 'a') as f:
                for n in range(5):
                    pair = f.create_group(f'files/run/e{n}/station_pairs/A__B_FNN_phase.npz')
                    pair.attrs.update(station_1='A', station_2='B', time_reference_ns=1)
                    for key, values in dict(common_freqs=[1.,2.], valid_frequency_mask=[True,True], freqs=[1.,2.]).items():
                        pair.create_dataset(key,data=values)
            _, ids, xyz, edges = load_rays(data)
            reference = root / 'reference'
            reference.mkdir()
            model = EarthGreenNet([.1, .1], [.4, .4], [.2, .25], edges)
            cp = reference / 'checkpoint.pt'
            torch.save(dict(model=model.state_dict(), voxel_ids=ids, coordinates_km=xyz,
                            configuration=dict(file=str(data), max_events=None, lr=.01)), cp)
            digest = sha256(cp)
            config = root / 'config.yaml'
            config.write_text(yaml.safe_dump(dict(device='cpu', optuna=dict(trials=2, epochs=2, eval_every=1,
                              validation_fraction=.2, seed=42, lambda1_range=[.001,1000.], lambda2_range=[.001,10000.]))))
            output = root / 'study'
            arguments = ['tune', str(reference), '--config', str(config), '--output', str(output)]
            with patch('sys.argv', arguments + ['--trials', '1']):
                main()
            with patch('sys.argv', arguments + ['--trials', '2']):
                main()
            study = optuna.load_study(study_name='earthgreen_lambdas', storage='sqlite:///' + str(output / 'study.sqlite3'))
            complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            self.assertEqual(len(complete), 2)
            for trial in complete:
                final = json.loads((output / f'trial_{trial.number:03d}/final.json').read_text())
                self.assertEqual(final['epochs'], 2)
                self.assertEqual(trial.value, final['validation']['cross_mean'])
                self.assertEqual(set(trial.intermediate_values), {1, 2})
            self.assertEqual(sha256(cp), digest)
            manifest = json.loads((output / 'study_config.json').read_text())
            self.assertFalse(set(manifest['train_events']) & set(manifest['validation_events']))
            self.assertTrue((output / 'best_params.yaml').is_file())
            self.assertTrue((output / 'search_results.png').is_file())
            # All three commands default to outputs beside the selected input,
            # not beside the repository or current working directory.
            with patch('sys.argv', ['tune', str(reference), '--config', str(config), '--trials', '1']):
                main()
            self.assertTrue((root / 'outputs/optuna_lambdas_1x2/best.json').is_file())
            with patch('sys.argv', ['earthgreen', str(data), '--config', str(config), '--epochs', '1',
                                   '--s-min', '.1', '--s-max', '.4', '--s-ref', '.2',
                                   '--lambda-spatial', '10', '--lambda-prior', '100']):
                train_main()
            trained = root / 'outputs/earthgreen'
            self.assertTrue((trained / 'configuration.yaml').is_file())
            with patch('sys.argv', ['diagnose', str(trained)]):
                diagnostic_main()
            self.assertTrue((root / 'outputs/gradient_analysis_earthgreen/results.json').is_file())
            config_data = yaml.safe_load(config.read_text())
            config_data['optuna']['epochs'] = 3
            config.write_text(yaml.safe_dump(config_data))
            with patch('sys.argv', arguments), self.assertRaises(SystemExit):
                main()


if __name__ == '__main__':
    unittest.main()
