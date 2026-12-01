import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import h5py
import numpy as np
import torch
import yaml

from earthgreen.data import load_event_splits
from earthgreen.workflow import fit, main, run


STAGE = 'create_input_tensor_files'
METRICS = f'collections/{STAGE}/metrics/metrics.json'


def write_input(path, splits):
    report = dict(sets={key: dict(event_ids=names) for key, names in splits.items()})
    with h5py.File(path, 'w') as archive:
        metadata = json.dumps(dict(header=dict(dataset_split=report)), indent=2)
        archive.create_dataset(METRICS, data=metadata.splitlines(), dtype=h5py.string_dtype())
        for event in sorted(set(sum(splits.values(), []))):
            included = archive.create_group(f'collections/{STAGE}/events/included/{event}')
            for station, length in (('A', 2.), ('B', 1.)):
                included.create_dataset(station + '.json', data=[0])
                ray = archive.create_group(f'files/run/{event}/{station}/{station}_FNN.npz')
                ray.attrs.update(status='complete', phase_available=True,
                                 coordinate_frame='study_area_cartesian', coordinate_units='km',
                                 Lk_units='km', frequency_units='Hz', phase_component='L',
                                 fft_phase_rule='common_utc_reference_rfft_v2', time_reference_ns=1)
                # The test event travels through a voxel absent from the fitted model.
                x = 0 if event == 'held_out' else 2
                ray.create_dataset('voxel_id', data=[f'{x},0,0'], dtype=h5py.string_dtype())
                phase = np.exp(1j * (-1.5 if station == 'A' and event == 'valid' else 0.))
                for key, value in dict(tensor=[[x, 0., 0.]], Lk=[length], freqs=[1.],
                                       D_phase=[phase], phase_defined_mask=[True],
                                       fnn_frequency_mask=[True]).items():
                    ray.create_dataset(key, data=value)
            pair = archive.create_group(f'files/run/{event}/station_pairs/A__B_FNN_phase.npz')
            pair.attrs.update(station_1='A', station_2='B', time_reference_ns=1)
            for key, value in dict(common_freqs=[1.], valid_frequency_mask=[True], freqs=[1.]).items():
                pair.create_dataset(key, data=value)


class WorkflowTests(unittest.TestCase):
    def test_validation_early_stopping_resets_patience_and_saves_actual_epoch(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = yaml.safe_load((Path(__file__).resolve().parents[1]/'configuration.yaml').read_text())
            settings['device']='cpu'
            settings['optuna']['early_stopping_patience'] = 2
            profile = tuple(np.array([value]) for value in (.1, .3, .2))
            grid = (np.array(['0,0,0']), np.zeros((1,3)), np.empty((0,2),dtype=np.int64))
            scores = [3., 3., 2., 2., 2.]
            diagnostics = [dict(validation_cross=x,validation_spatial=0.,validation_prior=0.) for x in scores]
            trial = MagicMock(number=0)
            folder = Path(directory)/'trial'
            with patch('earthgreen.workflow.train_epoch',return_value=dict(cross=1.,spatial=0.,prior=0.,total=1.)), \
                    patch('earthgreen.workflow.observation_count',return_value=1), \
                    patch('earthgreen.workflow.evaluate_epoch',return_value=dict(validation_cross=1.,validation_spatial=0.,validation_prior=0.)), \
                    patch('earthgreen.workflow.validate_epoch',side_effect=diagnostics), \
                    patch('earthgreen.workflow.save_curves'):
                _, history, epoch, score = fit('test',folder,{}, {},profile,grid,settings,'cpu',10,(1.,.1),
                                              validation={},trial=trial)
            self.assertEqual(len(history),5)
            self.assertEqual((epoch,score),(3,2.))
            final = torch.load(folder/'checkpoint.pt',weights_only=False)
            best = torch.load(folder/'best_checkpoint.pt',weights_only=False)
            self.assertEqual(final['epoch'],5)
            self.assertEqual(final['max_epochs'],10)
            self.assertEqual(best['epoch'],3)

    def test_new_runs_are_grouped_by_config_and_continuation_uses_explicit_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / 'experiment_a.json'
            config.write_text(json.dumps(dict(velocity_config=None)))
            args = ['earthgreen.workflow', str(root / 'input.hd5'), '--config', str(config)]
            with patch('earthgreen.workflow.run') as execute, patch('earthgreen.workflow.log'):
                with patch.object(sys, 'argv', [*args, '--stage', 'exploration']):
                    main()
                    main()
                first, second = [call.args[1] for call in execute.call_args_list]
                self.assertEqual(first.parent, root / 'outputs' / 'experiment_a')
                self.assertRegex(first.name, r'^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_\d{6}Z$')
                self.assertNotEqual(first, second)
                with patch.object(sys, 'argv', [*args, '--stage', 'optuna', '--output', str(first)]):
                    main()
                self.assertEqual(execute.call_args.args[1], first)
                self.assertEqual(execute.call_args.kwargs['stage'], 'optuna')

    def test_stored_splits_fresh_fits_and_best_epoch_selection(self):
        splits = dict(training=['train_a', 'train_b'], validation=['valid'], test=['held_out'])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'input.hd5'
            write_input(data, splits)
            profile = root / 'config.yaml'
            profile.write_text(yaml.safe_dump(dict(
                velocity_model=dict(depth_bin_edges_km=[0, 2], Vp=[5]),
                STUDY_AREA=dict(corners=dict(
                    bottom_SW=dict(local=[0, 0, 0], geo=[0, 0, 2]),
                    top_SW=dict(local=[0, 0, 2], geo=[0, 0, 0]))))))
            config = yaml.safe_load((Path(__file__).resolve().parents[1] / 'configuration.yaml').read_text())
            config['device']='cpu'
            config['exploration'].update(epochs=2, range_factors=[1e-12, 1e-11])
            config['optuna'].update(epochs=3, trials=1)
            output = root / 'result'
            run(data, output, config, profile)
            manifest = json.loads((output / 'datasets.json').read_text())
            for name, ids in splits.items():
                self.assertEqual(manifest[name], ids)
            self.assertEqual(len(manifest['exploration']), 1)
            self.assertEqual(manifest['final_training'], splits['training'])
            self.assertEqual(len(list(output.glob('trial_*'))), 2)
            for folder in (output / 'exploration', output / 'trial_000',
                           output / 'trial_001', output / 'final'):
                with np.load(folder / 'initial_state.npz') as state:
                    np.testing.assert_array_equal(state['a'], [0.])
                    np.testing.assert_array_equal(state['slowness_s_per_km'], [.2])
                self.assertTrue((folder / 'loss_curves.png').is_file())
            for folder in sorted(output.glob('trial_*')):
                rows = [json.loads(line) for line in (folder / 'history.jsonl').read_text().splitlines()]
                best = min(rows, key=lambda row: row['validation_cross'])
                self.assertEqual(best['epoch'], 1)
                self.assertIn('validation_prior', best)
                self.assertIn('validation_spatial', best)
                checkpoint = torch.load(folder / 'best_checkpoint.pt', weights_only=False)
                self.assertEqual(checkpoint['epoch'], best['epoch'])
                self.assertEqual(checkpoint['validation_cross'], best['validation_cross'])
                if folder.name == 'trial_000':
                    self.assertEqual((checkpoint['lambda1'], checkpoint['lambda2']), (0., 0.))
            best = json.loads((output / 'best.json').read_text())
            final = torch.load(output / 'final/checkpoint.pt', weights_only=False)
            self.assertEqual(final['epoch'], best['best_epoch'])
            self.assertEqual(final['training_events'], manifest['final_training'])
            with np.load(output / 'final/final_state.npz') as state:
                self.assertEqual(state['a_grid'].shape, (3, 1, 1))
                self.assertEqual(state['a_grid'][2, 0, 0], state['a'][0])
                self.assertTrue(np.isnan(state['a_grid'][:2]).all())
            test = json.loads((output / 'test.json').read_text())
            self.assertEqual(test['event_ids'], splits['test'])
            self.assertEqual(test['samples'], 1)
            self.assertAlmostEqual(test['cross_mean'], 2 - 2 * np.cos(2 * np.pi * .2))

            exploration = root / 'exploration_only'
            run(data, exploration, config, profile, stage='exploration')
            self.assertTrue((exploration / 'search_ranges.json').is_file())
            self.assertFalse((exploration / 'study.sqlite3').exists())
            self.assertFalse((exploration / 'final').exists())
            self.assertFalse((exploration / 'test.json').exists())
            for directory in (exploration, output):
                self.assertFalse(list(directory.rglob('*frequenc*.json')))
                self.assertFalse(list(directory.rglob('used_freqs*.json')))
            self.assertEqual((exploration / 'exploration/history.jsonl').read_bytes(),
                             (output / 'exploration/history.jsonl').read_bytes())
            with self.assertRaisesRegex(ValueError, 'requires .*best.json'):
                run(data, exploration, config, profile, stage='final')
            run(data, exploration, config, profile, stage='optuna')
            self.assertFalse((exploration / 'final').exists())
            run(data, exploration, config, profile, stage='final')
            self.assertFalse((exploration / 'test.json').exists())
            with self.assertRaisesRegex(ValueError, 'requires .*validation.json'):
                run(data, exploration, config, profile, stage='test')
            run(data, exploration, config, profile, stage='validation')
            run(data, exploration, config, profile, stage='test')
            for path in ('best.json', 'trials.csv', 'final/history.jsonl', 'test.json'):
                self.assertEqual((exploration / path).read_bytes(), (output / path).read_bytes())

    def test_overlapping_splits_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / 'input.hd5'
            write_input(data, dict(training=['same'], validation=['same'], test=['test']))
            with self.assertRaisesRegex(ValueError, 'overlapping'):
                load_event_splits(data)
